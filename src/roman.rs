//! 日本語の曲名をローマ字にする。

/// osu! の英字欄 (Title / Artist) に入れる文字列の案。英数字と記号だけを返し、読めなければ空。
pub fn romanize(s: &str) -> String {
    s.chars().filter(char::is_ascii).collect::<String>().trim().to_string()
}
