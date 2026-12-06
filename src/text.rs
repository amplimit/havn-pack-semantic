//! Words for keyword ranking, and pieces of text small enough to embed.

/// Characters a piece holds at most: about the 512 tokens the model reads,
/// for text in Chinese, where a character is about a token.
pub const PIECE_CHARS: usize = 480;

/// Whether `c` is written without spaces between words: Chinese, Japanese
/// and Korean.
pub fn spaceless(c: char) -> bool {
    matches!(u32::from(c),
        0x3040..=0x30FF
        | 0x3400..=0x4DBF
        | 0x4E00..=0x9FFF
        | 0xAC00..=0xD7AF
        | 0xF900..=0xFAFF
        | 0x20000..=0x2FFFF)
}

/// The words of `text` for keyword ranking, lowercase: runs of letters and
/// digits, and a run of Chinese, Japanese or Korean as its pairs of
/// characters (a single character alone as itself).
pub fn words(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut latin = String::new();
    let mut run: Vec<char> = Vec::new();
    let flush_run = |run: &mut Vec<char>, out: &mut Vec<String>| {
        match run.len() {
            0 => {}
            1 => out.push(run[0].to_string()),
            _ => out.extend(run.windows(2).map(|pair| pair.iter().collect::<String>())),
        }
        run.clear();
    };
    for c in text.chars() {
        if spaceless(c) {
            if !latin.is_empty() {
                out.push(std::mem::take(&mut latin));
            }
            run.push(c);
        } else if c.is_alphanumeric() {
            flush_run(&mut run, &mut out);
            latin.extend(c.to_lowercase());
        } else {
            flush_run(&mut run, &mut out);
            if !latin.is_empty() {
                out.push(std::mem::take(&mut latin));
            }
        }
    }
    flush_run(&mut run, &mut out);
    if !latin.is_empty() {
        out.push(latin);
    }
    out
}

/// `text` cut into pieces of at most [`PIECE_CHARS`] characters, at line
/// ends where it can be, else at a sentence's end or a space: each piece
/// with the numbers of its first and last lines, from 1. Blank pieces are
/// left out.
pub fn pieces(text: &str) -> Vec<(usize, usize, String)> {
    let mut out = Vec::new();
    let mut piece = String::new();
    let mut chars = 0;
    let mut first = 1;
    let mut line_no = 0;
    let mut push = |piece: &mut String, first: usize, last: usize| {
        if !piece.trim().is_empty() {
            out.push((first, last, piece.trim_end().to_string()));
        }
        piece.clear();
    };
    for line in text.lines() {
        line_no += 1;
        let length = line.chars().count();
        if chars > 0 && chars + length + 1 > PIECE_CHARS {
            push(&mut piece, first, line_no - 1);
            chars = 0;
        }
        if chars == 0 {
            first = line_no;
        }
        if length <= PIECE_CHARS {
            piece.push_str(line);
            piece.push('\n');
            chars += length + 1;
            continue;
        }
        // A line longer than a piece: cut where a sentence or word ends.
        let mut rest: &str = line;
        while rest.chars().count() > PIECE_CHARS {
            let limit = rest
                .char_indices()
                .nth(PIECE_CHARS)
                .map_or(rest.len(), |(at, _)| at);
            let cut = rest[..limit]
                .rfind(['。', '！', '？', '.', '!', '?', ';', '；'])
                .map(|at| at + rest[at..].chars().next().map_or(1, char::len_utf8))
                .or_else(|| rest[..limit].rfind(' ').map(|at| at + 1))
                .filter(|&at| at > limit / 2)
                .unwrap_or(limit);
            piece.push_str(&rest[..cut]);
            push(&mut piece, first, line_no);
            first = line_no;
            rest = &rest[cut..];
        }
        piece.push_str(rest);
        piece.push('\n');
        chars = rest.chars().count() + 1;
    }
    push(&mut piece, first, line_no.max(1));
    out
}

/// At most `max` characters of `text`, on one line, with "..." when cut.
pub fn excerpt(text: &str, max: usize) -> String {
    let flat: String = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if flat.chars().count() <= max {
        return flat;
    }
    let mut cut: String = flat.chars().take(max).collect();
    cut.push_str("...");
    cut
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn words_are_latin_runs_and_pairs_of_spaceless_characters() {
        assert_eq!(
            words("Kestrel moved to Postgres 17."),
            ["kestrel", "moved", "to", "postgres", "17"]
        );
        assert_eq!(
            words("去鹿特丹出差"),
            ["去鹿", "鹿特", "特丹", "丹出", "出差"]
        );
        assert_eq!(words("用Go写"), ["用", "go", "写"]);
        assert_eq!(words("東京で寿司"), ["東京", "京で", "で寿", "寿司"]);
        assert!(words("... --- !!!").is_empty());
    }

    #[test]
    fn pieces_keep_lines_together_and_cut_long_ones() {
        let text = "first line\nsecond line\n\nfourth";
        assert_eq!(
            pieces(text),
            [(1, 4, "first line\nsecond line\n\nfourth".into())]
        );

        let long = format!("{}。{}", "甲".repeat(400), "乙".repeat(400));
        let cut = pieces(&long);
        assert_eq!(cut.len(), 2, "{cut:?}");
        assert!(cut[0].2.ends_with('。'), "cut where the sentence ends");
        assert!(cut.iter().all(|(_, _, p)| p.chars().count() <= PIECE_CHARS));

        let lines: String = (1..=200)
            .map(|n| format!("line {n} of the file\n"))
            .collect();
        let cut = pieces(&lines);
        assert!(cut.len() > 1);
        assert_eq!(cut[0].0, 1);
        assert_eq!(
            cut[1].0,
            cut[0].1 + 1,
            "the next piece starts on the next line"
        );
        assert_eq!(cut.last().map(|p| p.1), Some(200));
        assert!(pieces("  \n\n ").is_empty());
    }

    #[test]
    fn an_excerpt_is_one_line_and_cut() {
        assert_eq!(excerpt("a\n b  c", 10), "a b c");
        assert_eq!(excerpt("abcdef", 3), "abc...");
    }
}
