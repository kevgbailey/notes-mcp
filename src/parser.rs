use std::path::{Path, PathBuf};

use pulldown_cmark::{Event, HeadingLevel, Parser, Tag, TagEnd};

/// A chunk of markdown content without embedding (pre-embedding stage).
#[derive(Debug, Clone)]
pub struct RawChunk {
    pub file_path: PathBuf,
    pub heading: String,
    pub content: String,
    pub heading_level: Option<u8>,
}

pub fn chunk_markdown(file_path: &Path, content: &str) -> Vec<RawChunk> {
    let parser = Parser::new(content);

    let file_name = file_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("Untitled")
        .to_string();

    let mut chunks = Vec::new();
    let mut current_heading = file_name.clone();
    let mut current_level: Option<u8> = None;
    let mut current_content = String::new();
    let mut in_heading = false;
    let mut heading_buf = String::new();

    for event in parser {
        match event {
            Event::Start(Tag::Heading { level, .. }) => {
                let level_num = heading_level_to_u8(level);

                // Only split on H2 and H3
                if level_num == 2 || level_num == 3 {
                    // Flush current chunk
                    let trimmed = current_content.trim();
                    if !trimmed.is_empty() {
                        chunks.push(RawChunk {
                            file_path: file_path.to_path_buf(),
                            heading: current_heading.clone(),
                            content: trimmed.to_string(),
                            heading_level: current_level,
                        });
                    }
                    current_content.clear();
                    current_level = Some(level_num);
                    in_heading = true;
                    heading_buf.clear();
                } else if level_num == 1 {
                    // H1 updates document title but doesn't split
                    in_heading = true;
                    heading_buf.clear();
                }
            }
            Event::End(TagEnd::Heading(level)) => {
                let level_num = heading_level_to_u8(level);
                if in_heading {
                    if level_num == 2 || level_num == 3 {
                        current_heading = heading_buf.trim().to_string();
                    }
                    // For H1, we don't change current_heading (it's the doc title context)
                    in_heading = false;
                }
            }
            Event::Text(text) | Event::Code(text) => {
                if in_heading {
                    heading_buf.push_str(&text);
                } else {
                    current_content.push_str(&text);
                }
            }
            Event::SoftBreak | Event::HardBreak => {
                if !in_heading {
                    current_content.push('\n');
                }
            }
            Event::Start(Tag::Paragraph) => {}
            Event::End(TagEnd::Paragraph) => {
                if !in_heading {
                    current_content.push_str("\n\n");
                }
            }
            Event::Start(Tag::Item) => {}
            Event::End(TagEnd::Item) => {
                if !in_heading {
                    current_content.push('\n');
                }
            }
            _ => {}
        }
    }

    // Flush final chunk
    let trimmed = current_content.trim();
    if !trimmed.is_empty() {
        chunks.push(RawChunk {
            file_path: file_path.to_path_buf(),
            heading: current_heading,
            content: trimmed.to_string(),
            heading_level: current_level,
        });
    }

    split_large_chunks(chunks)
}

/// Split chunks exceeding ~200 words into smaller paragraph-based sub-chunks.
fn split_large_chunks(chunks: Vec<RawChunk>) -> Vec<RawChunk> {
    const MAX_WORDS: usize = 200;

    let mut result = Vec::new();
    for chunk in chunks {
        let word_count = chunk.content.split_whitespace().count();
        if word_count <= MAX_WORDS {
            result.push(chunk);
            continue;
        }

        let paragraphs: Vec<&str> = chunk
            .content
            .split("\n\n")
            .map(|p| p.trim())
            .filter(|p| !p.is_empty())
            .collect();

        if paragraphs.len() <= 1 {
            // Can't split further on paragraph boundaries
            result.push(chunk);
            continue;
        }

        let mut current_content = String::new();
        let mut current_words = 0usize;
        let mut part_num = 1u32;

        for para in &paragraphs {
            let para_words = para.split_whitespace().count();
            if current_words > 0 && current_words + para_words > MAX_WORDS {
                result.push(RawChunk {
                    file_path: chunk.file_path.clone(),
                    heading: format!("{} (part {})", chunk.heading, part_num),
                    content: current_content.trim().to_string(),
                    heading_level: chunk.heading_level,
                });
                part_num += 1;
                current_content.clear();
                current_words = 0;
            }
            if !current_content.is_empty() {
                current_content.push_str("\n\n");
            }
            current_content.push_str(para);
            current_words += para_words;
        }

        if !current_content.trim().is_empty() {
            let heading = if part_num > 1 {
                format!("{} (part {})", chunk.heading, part_num)
            } else {
                chunk.heading.clone()
            };
            result.push(RawChunk {
                file_path: chunk.file_path.clone(),
                heading,
                content: current_content.trim().to_string(),
                heading_level: chunk.heading_level,
            });
        }
    }
    result
}

fn heading_level_to_u8(level: HeadingLevel) -> u8 {
    match level {
        HeadingLevel::H1 => 1,
        HeadingLevel::H2 => 2,
        HeadingLevel::H3 => 3,
        HeadingLevel::H4 => 4,
        HeadingLevel::H5 => 5,
        HeadingLevel::H6 => 6,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn test_basic_chunking() {
        let md = "# Title\n\nPreamble text.\n\n## Section A\n\nContent A.\n\n## Section B\n\nContent B.\n";
        let chunks = chunk_markdown(Path::new("test.md"), md);
        assert_eq!(chunks.len(), 3);
        assert_eq!(chunks[0].heading, "test");
        assert!(chunks[0].content.contains("Preamble text"));
        assert_eq!(chunks[1].heading, "Section A");
        assert!(chunks[1].content.contains("Content A"));
        assert_eq!(chunks[2].heading, "Section B");
        assert!(chunks[2].content.contains("Content B"));
    }

    #[test]
    fn test_no_headings() {
        let md = "Just some plain text without any headings.";
        let chunks = chunk_markdown(Path::new("notes.md"), md);
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].heading, "notes");
        assert!(chunks[0].content.contains("plain text"));
    }

    #[test]
    fn test_empty_file() {
        let chunks = chunk_markdown(Path::new("empty.md"), "");
        assert!(chunks.is_empty());
    }

    #[test]
    fn test_h3_splitting() {
        let md = "## Main\n\nIntro.\n\n### Sub\n\nDetail.\n";
        let chunks = chunk_markdown(Path::new("test.md"), md);
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].heading, "Main");
        assert_eq!(chunks[1].heading, "Sub");
    }

    #[test]
    fn test_large_chunk_splitting() {
        // Create 3 distinct paragraphs, each ~100 words
        let para1 = (0..100).map(|i| format!("alpha{}", i)).collect::<Vec<_>>().join(" ");
        let para2 = (0..100).map(|i| format!("beta{}", i)).collect::<Vec<_>>().join(" ");
        let para3 = (0..100).map(|i| format!("gamma{}", i)).collect::<Vec<_>>().join(" ");
        let md = format!("{}\n\n{}\n\n{}", para1, para2, para3);
        let chunks = chunk_markdown(Path::new("long-entry.md"), &md);
        // 300 words total > 200 word limit, 3 paragraphs, should split
        assert!(chunks.len() >= 2, "Expected >= 2 chunks, got {}", chunks.len());
        assert!(chunks[0].heading.contains("part 1"));
    }
}
