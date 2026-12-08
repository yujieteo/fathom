use crate::storage::SegmentRecord;
use anyhow::Result;
use std::path::Path;
use tantivy::collector::TopDocs;
use tantivy::query::{BooleanQuery, BoostQuery, Occur, Query, TermQuery};
use tantivy::schema::{
    Field, IndexRecordOption, NumericOptions, Schema, STORED, TextFieldIndexing, TextOptions,
    Value,
};
use tantivy::tokenizer::{Token, TokenStream, Tokenizer};
use tantivy::{Index, IndexReader, IndexWriter, ReloadPolicy, Term, doc};
use unicode_normalization::UnicodeNormalization;

pub const MULTILINGUAL_TOKENIZER: &str = "fathom_multilingual";

/// Unicode + CJK/non-spaced-script + code-identifier-aware tokenizer.
///
/// Addresses DigUp's explicit FTS5 limitations:
/// 1. Normalizes Unicode via NFC, strips Arabic harakat/tatweel, preserves Indic vowel marks.
/// 2. Splits camelCase & snake_case identifiers into sub-tokens while retaining the full identifier.
/// 3. Emits overlapping character unigrams + bigrams for non-spaced scripts (Han, Kana, Thai, Lao, Khmer, Myanmar).
#[derive(Clone, Default)]
pub struct FathomMultilingualTokenizer;

pub struct FathomTokenStream {
    tokens: Vec<Token>,
    index: usize,
}

impl TokenStream for FathomTokenStream {
    fn advance(&mut self) -> bool {
        if self.index < self.tokens.len() {
            self.index += 1;
            true
        } else {
            false
        }
    }

    fn token(&self) -> &Token {
        &self.tokens[self.index - 1]
    }

    fn token_mut(&mut self) -> &mut Token {
        &mut self.tokens[self.index - 1]
    }
}

#[inline]
fn is_non_spaced_script(c: char) -> bool {
    let u = c as u32;
    matches!(
        u,
        0x3040..=0x30FF   // Hiragana + Katakana
        | 0x3400..=0x4DBF // CJK Unified Ideographs Ext A
        | 0x4E00..=0x9FFF // CJK Unified Ideographs
        | 0xF900..=0xFAFF // CJK Compatibility Ideographs
        | 0x20000..=0x2A6DF // CJK Ext B
        | 0x0E00..=0x0E7F // Thai
        | 0x0E80..=0x0EFF // Lao
        | 0x1780..=0x17FF // Khmer
        | 0x1000..=0x109F // Myanmar
    )
}

#[inline]
fn is_arabic_diacritic(c: char) -> bool {
    let u = c as u32;
    matches!(u, 0x064B..=0x065F | 0x0670 | 0x0640)
}

#[inline]
fn is_indic_combining_mark(c: char) -> bool {
    let u = c as u32;
    matches!(
        u,
        0x0900..=0x0903 | 0x093A..=0x094F | 0x0951..=0x0957 | 0x0962..=0x0963
        | 0x0981..=0x0983 | 0x09BC | 0x09BE..=0x09CD | 0x09D7 | 0x09E2..=0x09E3
    )
}

pub fn normalize_text(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for c in input.nfc() {
        if is_arabic_diacritic(c) {
            continue;
        }
        // Normalize Arabic Alef variants and Ta Marbuta / Alef Maksura for lexical recall.
        let mapped = match c {
            'أ' | 'إ' | 'آ' => 'ا',
            'ى' => 'ي',
            'ة' => 'ه',
            _ => c,
        };
        out.push(mapped);
    }
    out
}

pub fn tokenize_multilingual(input: &str) -> Vec<String> {
    let norm = normalize_text(input);
    let mut result = Vec::new();
    let mut current = String::new();
    let mut cjk_run: Vec<char> = Vec::new();

    let flush_word = |buf: &mut String, out: &mut Vec<String>| {
        if buf.is_empty() {
            return;
        }
        let lower = buf.to_lowercase();
        out.push(lower.clone());

        // Split camelCase / snake_case / mixed digit boundaries for code & identifiers.
        let mut parts: Vec<String> = Vec::new();
        let mut sub = String::new();
        let chars: Vec<char> = buf.chars().collect();
        for i in 0..chars.len() {
            let c = chars[i];
            if c == '_' {
                if !sub.is_empty() {
                    parts.push(sub.to_lowercase());
                    sub.clear();
                }
                continue;
            }
            if i > 0 {
                let prev = chars[i - 1];
                let boundary = (prev.is_lowercase() && c.is_uppercase())
                    || (prev.is_alphabetic() && c.is_numeric())
                    || (prev.is_numeric() && c.is_alphabetic());
                if boundary && !sub.is_empty() {
                    parts.push(sub.to_lowercase());
                    sub.clear();
                }
            }
            sub.push(c);
        }
        if !sub.is_empty() {
            parts.push(sub.to_lowercase());
        }
        if parts.len() > 1 {
            for p in parts {
                if p.chars().count() >= 2 && p != lower {
                    out.push(p);
                }
            }
        }
        buf.clear();
    };

    let flush_cjk = |run: &mut Vec<char>, out: &mut Vec<String>| {
        if run.is_empty() {
            return;
        }
        // Emit character bigrams (primary precision) + unigrams (recall for single-char words).
        for i in 0..run.len() {
            out.push(run[i].to_string());
            if i + 1 < run.len() {
                let mut bg = String::with_capacity(6);
                bg.push(run[i]);
                bg.push(run[i + 1]);
                out.push(bg);
            }
        }
        run.clear();
    };

    for c in norm.chars() {
        if is_non_spaced_script(c) {
            flush_word(&mut current, &mut result);
            cjk_run.push(c);
        } else if c.is_alphanumeric() || c == '_' || is_indic_combining_mark(c) {
            flush_cjk(&mut cjk_run, &mut result);
            current.push(c);
        } else {
            flush_word(&mut current, &mut result);
            flush_cjk(&mut cjk_run, &mut result);
        }
    }
    flush_word(&mut current, &mut result);
    flush_cjk(&mut cjk_run, &mut result);
    result
}

impl Tokenizer for FathomMultilingualTokenizer {
    type TokenStream<'a> = FathomTokenStream;

    fn token_stream<'a>(&'a mut self, text: &'a str) -> Self::TokenStream<'a> {
        let terms = tokenize_multilingual(text);
        let tokens = terms
            .into_iter()
            .enumerate()
            .map(|(pos, t)| Token {
                offset_from: pos,
                offset_to: pos + t.len(),
                position: pos,
                text: t,
                position_length: 1,
            })
            .collect();
        FathomTokenStream { tokens, index: 0 }
    }
}

#[derive(Debug, Clone)]
pub struct LexicalHit {
    pub segment_id: i64,
    pub file_id: i64,
    pub bm25f: f64,
    pub matched_terms: usize,
    pub query_terms: usize,
}

pub struct LexicalIndex {
    index: Index,
    reader: IndexReader,
    writer: IndexWriter,
    f_segment_id: Field,
    f_file_id: Field,
    f_filename: Field,
    f_path: Field,
    f_symbols: Field,
    f_body: Field,
    f_ocr: Field,
}

impl LexicalIndex {
    pub fn open(dir: &Path) -> Result<Self> {
        let idx_dir = dir.join("tantivy");
        std::fs::create_dir_all(&idx_dir)?;

        let mut schema_builder = Schema::builder();
        let text_opts = TextOptions::default().set_indexing_options(
            TextFieldIndexing::default()
                .set_tokenizer(MULTILINGUAL_TOKENIZER)
                .set_index_option(IndexRecordOption::WithFreqsAndPositions),
        );
        let id_opts = NumericOptions::default().set_indexed().set_stored();

        let f_segment_id = schema_builder.add_i64_field("segment_id", id_opts.clone());
        let f_file_id = schema_builder.add_i64_field("file_id", STORED);
        let f_filename = schema_builder.add_text_field("filename", text_opts.clone());
        let f_path = schema_builder.add_text_field("path", text_opts.clone());
        let f_symbols = schema_builder.add_text_field("symbols", text_opts.clone());
        let f_body = schema_builder.add_text_field("body", text_opts.clone());
        let f_ocr = schema_builder.add_text_field("ocr", text_opts);
        let schema = schema_builder.build();

        let index = if idx_dir.join("meta.json").exists() {
            Index::open_in_dir(&idx_dir)?
        } else {
            Index::create_in_dir(&idx_dir, schema)?
        };
        index
            .tokenizers()
            .register(MULTILINGUAL_TOKENIZER, FathomMultilingualTokenizer);

        let writer = index.writer(32_000_000)?;
        let reader = index
            .reader_builder()
            .reload_policy(ReloadPolicy::Manual)
            .try_into()?;

        Ok(Self {
            index,
            reader,
            writer,
            f_segment_id,
            f_file_id,
            f_filename,
            f_path,
            f_symbols,
            f_body,
            f_ocr,
        })
    }

    pub fn upsert_segments(&mut self, segments: &[SegmentRecord]) -> Result<()> {
        for seg in segments {
            self.writer
                .delete_term(Term::from_field_i64(self.f_segment_id, seg.id));
            let filename = Path::new(&seg.path)
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("");
            self.writer.add_document(doc!(
                self.f_segment_id => seg.id,
                self.f_file_id => seg.file_id,
                self.f_filename => filename,
                self.f_path => seg.path.as_str(),
                self.f_symbols => seg.symbols.as_str(),
                self.f_body => format!("{}\n{}", seg.title, seg.body),
                self.f_ocr => seg.ocr_text.as_str(),
            ))?;
        }
        Ok(())
    }

    pub fn delete_segments(&mut self, segment_ids: &[i64]) -> Result<()> {
        for &id in segment_ids {
            self.writer
                .delete_term(Term::from_field_i64(self.f_segment_id, id));
        }
        Ok(())
    }

    pub fn commit(&mut self) -> Result<()> {
        self.writer.commit()?;
        self.reader.reload()?;
        Ok(())
    }

    /// Rebuild Tantivy completely from SQLite active segments (used during crash recovery
    /// if Tantivy doc count diverges from SQLite).
    pub fn rebuild_from(&mut self, segments: &[SegmentRecord]) -> Result<()> {
        self.writer.delete_all_documents()?;
        self.upsert_segments(segments)?;
        self.commit()?;
        Ok(())
    }

    pub fn doc_count(&self) -> u64 {
        self.reader.searcher().num_docs()
    }

    /// Field-weighted BM25F search across filename (3.0), symbols (2.5), path (1.5), body (1.0), ocr (1.0).
    pub fn search_bm25f(&self, query_text: &str, limit: usize) -> Result<Vec<LexicalHit>> {
        let mut raw_terms = tokenize_multilingual(query_text);
        raw_terms.sort();
        raw_terms.dedup();
        // Drop single-ASCII noise characters while keeping CJK unigrams and 2+ char terms.
        let terms: Vec<String> = raw_terms
            .into_iter()
            .filter(|t| {
                let first = t.chars().next().unwrap_or(' ');
                t.chars().count() >= 2 || is_non_spaced_script(first)
            })
            .collect();
        if terms.is_empty() || limit == 0 {
            return Ok(Vec::new());
        }

        let field_boosts: [(Field, f32); 5] = [
            (self.f_filename, 3.0),
            (self.f_symbols, 2.5),
            (self.f_path, 1.5),
            (self.f_body, 1.0),
            (self.f_ocr, 1.0),
        ];

        let mut clauses: Vec<(Occur, Box<dyn Query>)> = Vec::new();
        for term in &terms {
            let mut per_term_fields: Vec<(Occur, Box<dyn Query>)> = Vec::new();
            for &(field, boost) in &field_boosts {
                let tq = TermQuery::new(
                    Term::from_field_text(field, term),
                    IndexRecordOption::WithFreqs,
                );
                per_term_fields.push((Occur::Should, Box::new(BoostQuery::new(Box::new(tq), boost))));
            }
            clauses.push((Occur::Should, Box::new(BooleanQuery::new(per_term_fields))));
        }

        let query = BooleanQuery::new(clauses);
        let searcher = self.reader.searcher();
        let top_docs = searcher.search(&query, &TopDocs::with_limit(limit))?;

        let mut hits = Vec::with_capacity(top_docs.len());
        for (score, doc_addr) in top_docs {
            let retrieved: tantivy::TantivyDocument = searcher.doc(doc_addr)?;
            let seg_id = retrieved
                .get_first(self.f_segment_id)
                .and_then(|v| v.as_i64())
                .unwrap_or(0);
            let file_id = retrieved
                .get_first(self.f_file_id)
                .and_then(|v| v.as_i64())
                .unwrap_or(0);
            hits.push(LexicalHit {
                segment_id: seg_id,
                file_id,
                bm25f: score as f64,
                matched_terms: terms.len(),
                query_terms: terms.len(),
            });
        }
        Ok(hits)
    }

    pub fn index(&self) -> &Index {
        &self.index
    }
}
