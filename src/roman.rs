//! 日本語の曲名をローマ字にする。
//!
//! かなは修正ヘボン式。長音符は直前の母音を重ね、っち は tchi、母音や や行の前の ん は n' と書く。
//! 漢字の読みは Windows の日本語解析に頼る。読めない文字が1つでもあれば空を返す
//! （「私たちのオカルト」が "Tachi no Okaruto" のように半端に残ると、正しそうに見えて気付きにくい）。

/// 解析で得た単語
struct Word {
    /// 元の表記
    text: String,
    /// 読み（かな）
    yomi: String,
    /// 文節の始まりか
    phrase: bool,
}

/// 漢字を含むかなの並びを単語に分ける。読めないときは None
type Reader<'a> = &'a dyn Fn(&str) -> Option<Vec<Word>>;

/// これより長い入力は読まない（文字数）
const LONGEST: usize = 500;

/// osu! の英字欄 (Title / Artist) に入れる文字列の案。英数字と記号だけを返し、読めなければ空。
pub fn romanize(s: &str) -> String {
    convert(s, &analyze)
}

enum Token {
    /// 元からある ASCII（そのまま）
    Lit(char),
    /// ローマ字にした単語
    Word(String),
    Open(char),
    Close(char),
    Space,
}

fn convert(s: &str, reader: Reader) -> String {
    if s.chars().count() > LONGEST {
        return String::new();
    }
    let s = normalize(s);
    let mut out = vec![];
    let mut chars = s.as_slice();
    while let Some(&c) = chars.first() {
        let n = chars.iter().position(|&c| !japanese(c)).unwrap_or(chars.len());
        if n > 0 {
            let run = &chars[..n];
            if run.iter().any(|&c| kanji(c)) {
                if !read(run, reader, &mut out) {
                    return String::new();
                }
            } else {
                let followed = chars[n..].iter().any(|c| c.is_alphanumeric());
                kana_run(run, followed, &mut out);
            }
            chars = &chars[n..];
            continue;
        }
        chars = &chars[1..];
        if c.is_ascii_graphic() {
            out.push(Token::Lit(c));
        } else if c.is_whitespace() || "・･·•‧".contains(c) {
            out.push(Token::Space);
        } else if !symbol(c, &mut out) {
            if let Some(a) = latin(c) {
                out.extend(a.chars().map(Token::Lit));
            } else if c.is_alphabetic() {
                return String::new();
            }
        }
    }
    join(&out)
}

/// 単語の間に空白を補いながらつなぐ。
fn join(tokens: &[Token]) -> String {
    let mut out = String::new();
    // 直前がローマ字の単語か閉じ括弧か
    let (mut word, mut closed) = (false, false);
    for t in tokens {
        let after = word || closed;
        let last = out.chars().last();
        let space = match t {
            Token::Word(_) | Token::Open(_) => {
                after || last.is_some_and(|c| c.is_ascii_alphanumeric() || ".,!?)]}".contains(c))
            }
            Token::Lit(c) => after && (*c == '(' || c.is_ascii_alphanumeric()),
            Token::Close(_) | Token::Space => false,
        };
        if space || matches!(t, Token::Space) {
            out.push(' ');
        }
        match t {
            Token::Lit(c) | Token::Open(c) | Token::Close(c) => out.push(*c),
            Token::Word(w) => out.push_str(w),
            Token::Space => {}
        }
        word = matches!(t, Token::Word(_));
        closed = matches!(t, Token::Close(_));
    }
    let out = out.split_whitespace().collect::<Vec<_>>().join(" ");
    if out.contains(|c: char| c.is_ascii_alphanumeric()) { out } else { String::new() }
}

/// 全角英数と半角カナを普通の形にし、濁点をまとめ、飾りの結合文字を落とす。
fn normalize(s: &str) -> Vec<char> {
    const HALF: &str = "。「」、・ヲァィゥェォャュョッーアイウエオカキクケコサシスセソ\
                        タチツテトナニヌネノハヒフヘホマミムメモヤユヨラリルレロワン゛゜";
    let mut out: Vec<char> = vec![];
    for c in s.chars() {
        let c = match c {
            '\u{ff01}'..='\u{ff5e}' => char::from_u32(c as u32 - 0xfee0).unwrap_or(c),
            '\u{ff61}'..='\u{ff9f}' => HALF.chars().nth(c as usize - 0xff61).unwrap_or(c),
            _ => c,
        };
        match c {
            '\u{3099}' | '゛' => {
                if let Some(v) = out.last().and_then(|&p| voiced(p)) {
                    *out.last_mut().unwrap() = v;
                }
            }
            '\u{309a}' | '゜' => {
                if let Some(p) = out.last_mut().filter(|p| "はひふへほハヒフヘホ".contains(**p)) {
                    *p = char::from_u32(*p as u32 + 2).unwrap_or(*p);
                }
            }
            // 欧文の結合文字、異体字の指定、幅の無い文字
            '\u{300}'..='\u{36f}' | '\u{fe00}'..='\u{fe0f}' | '\u{200b}'..='\u{200f}' | '\u{feff}' => {}
            _ => out.push(c),
        }
    }
    out
}

fn voiced(c: char) -> Option<char> {
    match c {
        'う' => Some('ゔ'),
        'ウ' => Some('ヴ'),
        'ワ' => Some('ヷ'),
        'ゝ' => Some('ゞ'),
        'ヽ' => Some('ヾ'),
        _ if "かきくけこさしすせそたちつてとはひふへほカキクケコサシスセソタチツテトハヒフヘホ"
            .contains(c) =>
        {
            char::from_u32(c as u32 + 1)
        }
        _ => None,
    }
}

fn kana(c: char) -> bool {
    matches!(c, 'ぁ'..='ゖ' | 'ゝ' | 'ゞ' | 'ァ'..='ヺ' | 'ー'..='ヾ')
}

fn kanji(c: char) -> bool {
    matches!(c, '々'..='〇' | '\u{3400}'..='\u{4dbf}' | '\u{4e00}'..='\u{9fff}'
        | '\u{f900}'..='\u{faff}' | '\u{20000}'..='\u{3ffff}')
}

fn japanese(c: char) -> bool {
    kana(c) || kanji(c)
}

fn symbol(c: char, out: &mut Vec<Token>) -> bool {
    use Token::{Close, Lit, Open};
    let text = match c {
        '「' | '『' | '“' | '〝' => return put(out, Open('"')),
        '」' | '』' | '”' | '〟' => return put(out, Close('"')),
        '【' | '〔' | '［' => return put(out, Open('[')),
        '】' | '〕' | '］' => return put(out, Close(']')),
        '〈' | '《' => return put(out, Open('<')),
        '〉' | '》' => return put(out, Close('>')),
        '。' => return put(out, Close('.')),
        '、' => return put(out, Close(',')),
        '…' => "...",
        '‥' => "..",
        '〜' | '∼' | '〰' => "~",
        '‐'..='―' | '−' => "-",
        '‘' | '’' | '′' => "'",
        '″' => "\"",
        '×' | '✕' => "x",
        '→' | '⇒' => "->",
        '←' => "<-",
        '★' | '☆' | '✦' | '✧' | '✩' => "*",
        '♥' | '♡' => "<3",
        '≠' => "!=",
        '①'..='⑳' => {
            out.extend((c as u32 - '①' as u32 + 1).to_string().chars().map(Lit));
            return true;
        }
        'Ⅰ'..='Ⅻ' | 'ⅰ'..='ⅻ' => {
            const ROMAN: [&str; 12] =
                ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII"];
            ROMAN[(c as usize - 'Ⅰ' as usize) % 16]
        }
        _ => return false,
    };
    out.extend(text.chars().map(Lit));
    true
}

fn put(out: &mut Vec<Token>, t: Token) -> bool {
    out.push(t);
    true
}

/// アクセント付きの欧文字を素の字にする。
fn latin(c: char) -> Option<&'static str> {
    const TABLE: [(&str, &str); 55] = [
        ("ÀÁÂÃÄÅĀĂĄ", "A"),
        ("àáâãäåāăą", "a"),
        ("ÇĆĈĊČ", "C"),
        ("çćĉċč", "c"),
        ("ÐĎĐ", "D"),
        ("ðďđ", "d"),
        ("ÈÉÊËĒĔĖĘĚ", "E"),
        ("èéêëēĕėęě", "e"),
        ("ĜĞĠĢ", "G"),
        ("ĝğġģ", "g"),
        ("ĤĦ", "H"),
        ("ĥħ", "h"),
        ("ÌÍÎÏĨĪĬĮİ", "I"),
        ("ìíîïĩīĭįı", "i"),
        ("Ĵ", "J"),
        ("ĵ", "j"),
        ("Ķ", "K"),
        ("ķĸ", "k"),
        ("ĹĻĽĿŁ", "L"),
        ("ĺļľŀł", "l"),
        ("ÑŃŅŇŊ", "N"),
        ("ñńņňŉŋ", "n"),
        ("ÒÓÔÕÖØŌŎŐ", "O"),
        ("òóôõöøōŏő", "o"),
        ("ŔŖŘ", "R"),
        ("ŕŗř", "r"),
        ("ŚŜŞŠȘ", "S"),
        ("śŝşšșſ", "s"),
        ("ŢŤŦȚ", "T"),
        ("ţťŧț", "t"),
        ("ÙÚÛÜŨŪŬŮŰŲ", "U"),
        ("ùúûüũūŭůűų", "u"),
        ("Ŵ", "W"),
        ("ŵ", "w"),
        ("ÝŶŸ", "Y"),
        ("ýÿŷ", "y"),
        ("ŹŻŽ", "Z"),
        ("źżž", "z"),
        ("Æ", "AE"),
        ("æ", "ae"),
        ("Œ", "OE"),
        ("œ", "oe"),
        ("Þ", "Th"),
        ("þ", "th"),
        ("ß", "ss"),
        ("ẞ", "SS"),
        ("Ĳ", "IJ"),
        ("ĳ", "ij"),
        ("¡", "!"),
        ("¿", "?"),
        ("«»", "\""),
        ("÷", "/"),
        ("±", "+-"),
        ("²", "2"),
        ("³", "3"),
    ];
    TABLE.iter().find(|t| t.0.contains(c)).map(|t| t.1)
}

/// 1文字の助詞のローマ字。
fn particle(s: &str) -> Option<&'static str> {
    Some(match s {
        "は" => "wa",
        "へ" => "e",
        "を" => "o",
        "の" => "no",
        "が" => "ga",
        "と" => "to",
        "に" => "ni",
        "で" => "de",
        "も" => "mo",
        "や" => "ya",
        "な" => "na",
        "から" => "kara",
        "まで" => "made",
        _ => return None,
    })
}

/// 助詞は小文字。ただし先頭では大文字で始める。
fn push_particle(p: &str, out: &mut Vec<Token>) {
    let first = !out.iter().any(|t| matches!(t, Token::Word(_) | Token::Lit(_)));
    out.push(Token::Word(if first { capital(p) } else { p.to_string() }));
}

fn push_word(kana: &[char], out: &mut Vec<Token>) {
    let r = romaji(kana);
    if !r.is_empty() {
        out.push(Token::Word(capital(&r)));
    }
}

fn capital(s: &str) -> String {
    let mut c = s.chars();
    c.next().map(|f| f.to_ascii_uppercase()).into_iter().chain(c).collect()
}

fn katakana(c: char) -> bool {
    matches!(c, 'ァ'..='ヺ' | 'ヽ' | 'ヾ')
}

/// かなだけの並びを、ひらがなとカタカナの境目と助詞で分ける。
fn kana_run(run: &[char], followed: bool, out: &mut Vec<Token>) {
    // 区切る位置。長音符はどちらの種類にも続けて読む
    let mut cuts = vec![0];
    let mut kata = katakana(run[0]);
    for (i, &c) in run.iter().enumerate() {
        if c != 'ー' && katakana(c) != kata {
            kata = !kata;
            cuts.push(i);
        }
    }
    cuts.push(run.len());
    let mut parts: Vec<&[char]> = vec![];
    let mut from = 0;
    for w in cuts.windows(2) {
        // 「サボる」「エモい」の送りがなは前につける
        let tail = matches!(run[w[0]..w[1]], ['る' | 'り' | 'っ' | 'い'] | ['っ', 'た' | 'て']);
        if tail && !parts.is_empty() {
            parts.pop();
        } else {
            from = w[0];
        }
        parts.push(&run[from..w[1]]);
    }
    for (i, &part) in parts.iter().enumerate() {
        if katakana(part[0]) {
            push_word(part, out);
            continue;
        }
        // を はいつも助詞
        for (j, mut piece) in part.split(|&c| c == 'を').enumerate() {
            if j > 0 {
                push_particle("o", out);
            }
            if piece.is_empty() {
                continue;
            }
            let word: String = piece.iter().collect();
            let after = out.iter().any(|t| matches!(t, Token::Word(_) | Token::Lit(_)));
            if after && let Some(p) = particle(&word) {
                push_particle(p, out);
                continue;
            }
            if let "こんにちは" | "こんばんは" = word.as_str() {
                let r = romaji(&piece[..piece.len() - 1]);
                out.push(Token::Word(capital(&r) + "wa"));
                continue;
            }
            // 別の種類の文字にはさまれた「の」を離す
            if after && j == 0 && piece.len() > 1 && piece[0] == 'の' {
                push_particle("no", out);
                piece = &piece[1..];
            }
            let next = (i + 1 < parts.len() || followed) && piece.len() > 1
                && piece.ends_with(&['の'])
                // この・その・あの・どの は1語
                && !matches!(piece, ['こ' | 'そ' | 'あ' | 'ど', 'の']);
            push_word(&piece[..piece.len() - usize::from(next)], out);
            if next {
                push_particle("no", out);
            }
        }
    }
}

fn hiragana(c: char) -> char {
    match c {
        'ァ'..='ヶ' => char::from_u32(c as u32 - 0x60).unwrap_or(c),
        _ => c,
    }
}

/// 「初音ミクの消失」のように1語で返ったものを、中のカタカナ（と直後の「の」）で分ける。
fn split_word(w: Word, out: &mut Vec<Word>) {
    let text = normalize(&w.text);
    let in_kata = |c: &char| katakana(*c) || *c == 'ー';
    let Some(start) = text.windows(2).position(|p| katakana(p[0]) && in_kata(&p[1])) else {
        return out.push(w);
    };
    let end = start + text[start..].iter().take_while(|c| in_kata(c)).count();
    let yomi: String = normalize(&w.yomi).into_iter().map(hiragana).collect();
    let needle: String = text[start..end].iter().copied().map(hiragana).collect();
    // 前に字があるなら、その読みが最低1文字ある
    let skip = if start > 0 { yomi.chars().next().map_or(0, char::len_utf8) } else { 0 };
    let Some(at) = yomi.get(skip..).and_then(|y| y.find(&needle)).map(|i| i + skip) else {
        return out.push(w);
    };
    if start == 0 && (end == text.len() || at != 0) {
        return out.push(w);
    }
    let word = |t: &[char], yomi: &str, phrase| Word { text: t.iter().collect(), yomi: yomi.into(), phrase };
    if start > 0 {
        out.push(word(&text[..start], &yomi[..at], w.phrase));
    }
    let kata = text[start..end].iter().collect::<String>();
    out.push(Word { text: kata.clone(), yomi: kata, phrase: start > 0 || w.phrase });
    let (mut rest, mut sound) = (&text[end..], &yomi[at + needle.len()..]);
    if rest.first() == Some(&'の')
        && let Some(after) = sound.strip_prefix('の')
    {
        out.push(word(&rest[..1], "の", false));
        (rest, sound) = (&rest[1..], after);
    }
    if !rest.is_empty() {
        split_word(word(rest, sound, kanji(rest[0]) || katakana(rest[0])), out);
    }
}

/// 漢字を含む並びを解析して、文節ごとの単語にする。
fn read(run: &[char], reader: Reader, out: &mut Vec<Token>) -> bool {
    // 解析は一度に 100 文字（UTF-16）未満しか受け付けない
    let mut words = vec![];
    for chunk in run.chunks(45) {
        let chunk: String = chunk.iter().collect();
        let Some(w) = reader(&chunk) else { return false };
        let shown: Vec<char> = w.iter().flat_map(|w| normalize(&w.text)).collect();
        if !shown.into_iter().eq(chunk.chars()) {
            return false;
        }
        w.into_iter().for_each(|w| split_word(w, &mut words));
    }
    let after = out.iter().any(|t| matches!(t, Token::Word(_) | Token::Lit(_)));
    let mut pending: Vec<char> = vec![];
    let mut split = false;
    let mut before = String::new();
    for (i, w) in words.iter().enumerate() {
        // かなの単語は表記のまま（長音符が残る）、漢字は読みを使う
        let own: Vec<char> = normalize(&w.text);
        let sound = if own.iter().all(|&c| kana(c)) { own } else { normalize(&w.yomi) };
        if sound.is_empty() || !sound.iter().all(|&c| kana(c)) {
            return false;
        }
        let is_particle = particle(&w.text)
            .filter(|_| if i == 0 { after } else { !w.phrase })
            // 「死んで」「泳いで」の で は動詞の一部
            .filter(|_| !(w.text == "で" && before.ends_with(['ん', 'い'])));
        before.clone_from(&w.text);
        if let Some(p) = is_particle {
            push_word(&std::mem::take(&mut pending), out);
            push_particle(p, out);
            split = true;
            continue;
        }
        if w.phrase || split {
            push_word(&std::mem::take(&mut pending), out);
        }
        split = false;
        pending.extend(sound);
    }
    push_word(&pending, out);
    true
}

/// かな1文字（ひらがなに直したもの）のローマ字。
fn mora(c: char) -> &'static str {
    const TABLE: [&str; 86] = [
        "a", "a", "i", "i", "u", "u", "e", "e", "o", "o", "ka", "ga", "ki", "gi", "ku", "gu", "ke", "ge",
        "ko", "go", "sa", "za", "shi", "ji", "su", "zu", "se", "ze", "so", "zo", "ta", "da", "chi", "ji", "",
        "tsu", "zu", "te", "de", "to", "do", "na", "ni", "nu", "ne", "no", "ha", "ba", "pa", "hi", "bi",
        "pi", "fu", "bu", "pu", "he", "be", "pe", "ho", "bo", "po", "ma", "mi", "mu", "me", "mo", "ya", "ya",
        "yu", "yu", "yo", "yo", "ra", "ri", "ru", "re", "ro", "wa", "wa", "i", "e", "o", "n", "vu", "ka",
        "ke",
    ];
    match c {
        'ぁ'..='ゖ' => TABLE[c as usize - 'ぁ' as usize],
        _ => "",
    }
}

/// 小さい ぁぃぅぇぉゃゅょゎ が前の音と合わさる形。
fn combine(head: &str, small: char) -> Option<String> {
    let v = mora(small);
    if "ゃゅょ".contains(small) {
        return match head {
            "shi" | "chi" | "ji" => Some(head.replace('i', &v[1..])),
            "te" | "de" | "fu" | "vu" => Some(format!("{}{v}", &head[..1])),
            _ if head.len() > 1 && head.ends_with('i') => Some(head.replace('i', v)),
            _ => None,
        };
    }
    if !"ぁぃぅぇぉゎ".contains(small) {
        return None;
    }
    let v = if small == 'ゎ' { "a" } else { v };
    match (head, v) {
        ("fu" | "vu" | "tsu", _) => Some(format!("{}{v}", head.trim_end_matches('u'))),
        ("shi" | "chi" | "ji", "e") => Some(head.replace('i', v)),
        ("te" | "de", "i") | ("to" | "do", "u") => Some(format!("{}{v}", &head[..1])),
        ("u", "i" | "e" | "o") => Some(format!("w{v}")),
        ("i", "e") => Some("ye".into()),
        ("ku" | "gu", "a" | "i" | "e" | "o") => Some(format!("{}w{v}", &head[..1])),
        ("su" | "zu", "i") => Some(format!("{}i", &head[..1])),
        ("ki" | "gi" | "ni" | "hi" | "bi" | "pi" | "mi" | "ri", "e") => Some(format!("{}y{v}", &head[..1])),
        _ => None,
    }
}

/// かなの並びをローマ字にする。
fn romaji(kana: &[char]) -> String {
    let mut morae: Vec<String> = vec![];
    // っ の直後の位置
    let mut doubled = vec![];
    let mut last = None;
    for &c in kana {
        // 繰り返し記号は前の字をもう一度
        let c = match c {
            'ゝ' | 'ヽ' => last.unwrap_or(c),
            'ゞ' | 'ヾ' => last.and_then(voiced).or(last).unwrap_or(c),
            _ => c,
        };
        last = Some(c);
        let c = match c {
            'ァ'..='ヶ' => char::from_u32(c as u32 - 0x60).unwrap_or(c),
            _ => c,
        };
        match c {
            'っ' => doubled.push(morae.len()),
            'ー' => {
                let v = morae.last().and_then(|m| m.chars().last()).filter(|c| "aiueo".contains(*c));
                morae.extend(v.map(String::from));
            }
            'ヷ'..='ヺ' => morae.push(["va", "vi", "ve", "vo"][c as usize - 'ヷ' as usize].into()),
            _ => {
                if let Some(m) = morae.last().and_then(|h| combine(h, c)) {
                    *morae.last_mut().unwrap() = m;
                } else if !mora(c).is_empty() {
                    morae.push(mora(c).into());
                }
            }
        }
    }
    let mut out = String::new();
    for (i, m) in morae.iter().enumerate() {
        if doubled.contains(&i) {
            match m.chars().next() {
                Some('c') => out.push('t'),
                Some(c) if !"aiueon".contains(c) => out.push(c),
                _ => {}
            }
        }
        out.push_str(m);
        if m == "n" && morae.get(i + 1).is_some_and(|n| n.starts_with(['a', 'i', 'u', 'e', 'o', 'y'])) {
            // "n" だけの音は ん
            out.push('\'');
        }
    }
    out
}

/// Windows の日本語解析。使えない PC や失敗したときは None。
#[cfg(windows)]
fn analyze(run: &str) -> Option<Vec<Word>> {
    use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
    use std::sync::mpsc;
    use std::time::Duration;

    use windows::Globalization::JapanesePhoneticAnalyzer;
    use windows::Win32::System::Com::{COINIT_APARTMENTTHREADED, CoInitializeEx, CoUninitialize};
    use windows::core::HSTRING;

    static STUCK: AtomicBool = AtomicBool::new(false);
    if STUCK.load(Relaxed) {
        return None;
    }
    let input = HSTRING::from(run);
    let (send, receive) = mpsc::channel();
    // この解析はシングルスレッド アパートメントでしか作れない。呼び出し元の COM の状態を変えず、
    // 固まっても待ち続けないように、専用のスレッドで呼ぶ
    std::thread::Builder::new()
        .spawn(move || {
            let words = || -> windows::core::Result<Vec<Word>> {
                JapanesePhoneticAnalyzer::GetWords(&input)?
                    .into_iter()
                    .map(|w| {
                        Ok(Word {
                            text: w.DisplayText()?.to_string_lossy(),
                            yomi: w.YomiText()?.to_string_lossy(),
                            phrase: w.IsPhraseStart()?,
                        })
                    })
                    .collect()
            };
            // SAFETY: 作ったばかりのスレッドで初期化し、使った物を手放してから終了処理をする
            if unsafe { CoInitializeEx(None, COINIT_APARTMENTTHREADED) }.is_ok() {
                let found = words().ok();
                unsafe { CoUninitialize() };
                let _ = send.send(found);
            }
        })
        .ok()?;
    match receive.recv_timeout(Duration::from_secs(5)) {
        Ok(words) => words.filter(|w| !w.is_empty()),
        Err(e) => {
            STUCK.store(e == mpsc::RecvTimeoutError::Timeout, Relaxed);
            None
        }
    }
}

#[cfg(not(windows))]
fn analyze(_run: &str) -> Option<Vec<Word>> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn none(_: &str) -> Option<Vec<Word>> {
        None
    }

    fn check(cases: &[(&str, &str)]) {
        for (input, want) in cases {
            assert_eq!(convert(input, &none), *want, "{input}");
        }
    }

    #[test]
    fn kana_table() {
        check(&[
            ("あいうえお かきくけこ さしすせそ", "Aiueo Kakikukeko Sashisuseso"),
            ("たちつてと はひふへほ らりるれろ", "Tachitsuteto Hahifuheho Rarirurero"),
            ("がぎぐげご ざじずぜぞ だぢづでど ぱぴぷぺぽ", "Gagigugego Zajizuzezo Dajizudedo Papipupepo"),
            ("きゃしゅちょじゃりゅ", "Kyashuchojaryu"),
            ("ファ ティ ヴ ウィ チェ シェ ジェ", "Fa Ti Vu Wi Che She Je"),
            ("デュ トゥ ツァ イェ クァ フュ ヴュ", "Dyu Tu Tsa Ye Kwa Fyu Vyu"),
            ("ヷヺ ねぇ いすゞ", "Vavo Nee Isuzu"),
        ]);
    }

    #[test]
    fn sokuon_long_vowels_and_n() {
        check(&[
            ("マッチ", "Matchi"),
            ("ずっと きっぷ いっしょ", "Zutto Kippu Issho"),
            ("あっ", "A"),
            ("スーパースター", "Suupaasutaa"),
            ("ーん", "N"),
            ("こんや しんい かんな", "Kon'ya Shin'i Kanna"),
        ]);
    }

    #[test]
    fn widths_marks_and_symbols() {
        check(&[
            ("ｶﾞﾝﾀﾞﾑ ﾊﾟｰﾃｨｰ", "Gandamu Paatii"),
            ("か\u{3099}は\u{309a}", "Gapa"),
            ("ＡＢＣ　１２３！？", "ABC 123!?"),
            ("「ゆめ」。【MV】、ほし", "\"Yume\". [MV], Hoshi"),
            ("ラブ★ソング〜りみっくす〜", "Rabu*Songu~Rimikkusu~"),
            ("Café Über Straße", "Cafe Uber Strasse"),
            ("e\u{301} Ⅱ ①", "e II 1"),
        ]);
    }

    #[test]
    fn words_and_particles() {
        check(&[
            ("わたしたちのオカルト", "Watashitachi no Okaruto"),
            ("ぼくらのMUSIC", "Bokura no MUSIC"),
            ("オカルトのまほう", "Okaruto no Mahou"),
            ("きみをのせて", "Kimi o Nosete"),
            ("ゆめ の なか へ", "Yume no Naka e"),
            ("こんにちはワールド", "Konnichiwa Waarudo"),
            ("サボるエモい", "Saboru Emoi"),
            ("ハッピー・シンセサイザ", "Happii Shinsesaiza"),
            ("もののけ", "Mononoke"),
            ("このセカイ あのコ", "Kono Sekai Ano Ko"),
        ]);
    }

    #[test]
    fn keeps_ascii_and_rejects_the_unreadable() {
        check(&[
            ("  ABC*27 feat. XY (TV size)  ", "ABC*27 feat. XY (TV size)"),
            ("a\nb\tc\u{7}", "a b c"),
            ("", ""),
            ("。。★", ""),
            ("!!!", ""),
            ("私たちのオカルト", ""),
            ("Lemon 花火", ""),
            ("사랑 love", ""),
            ("Love🎵", "Love"),
            ("ゆめ（TV）", "Yume (TV)"),
        ]);
        assert_eq!(convert(&"あ".repeat(LONGEST + 1), &none), "");
    }

    /// 解析の代わり。"表記/読み" を空白で区切り、+ が付くものは文節の途中
    fn fake(words: &'static str) -> impl Fn(&str) -> Option<Vec<Word>> {
        move |_| {
            Some(
                words
                    .split(' ')
                    .map(|w| {
                        let phrase = !w.starts_with('+');
                        let (text, yomi) = w.trim_start_matches('+').split_once('/').unwrap();
                        Word { text: text.into(), yomi: yomi.into(), phrase }
                    })
                    .collect(),
            )
        }
    }

    #[test]
    fn joins_kanji_readings() {
        for (input, words, want) in [
            ("私たちのオカルト", "私/わたし +たち/たち +の/の オカルト/おかると", "Watashitachi no Okaruto"),
            ("夜に駆ける", "夜/よる +に/に 駆け/かけ +る/る", "Yoru ni Kakeru"),
            (
                "残酷な天使のテーゼ",
                "残酷/ざんこく +な/な 天使/てんし +の/の テーゼ/てーぜ",
                "Zankoku na Tenshi no Teeze",
            ),
            ("死んで本で", "死ん/しん +で/で 本/ほん +で/で", "Shinde Hon de"),
            ("大嫌いなはず", "大/だい +嫌い/きらい +な/な +はず/はず", "Daikirai na Hazu"),
        ] {
            assert_eq!(convert(input, &fake(words)), want);
        }
        let one = fake("初音ミクの消失/はつねみくのしょうしつ");
        assert_eq!(convert("初音ミクの消失", &one), "Hatsune Miku no Shoushitsu");
        let honorific = fake("初音ミクちゃん/はつねみくちゃん");
        assert_eq!(convert("初音ミクちゃん", &honorific), "Hatsune Mikuchan");
        assert_eq!(convert("Lemonの花", &fake("の/の 花/はな")), "Lemon no Hana");
        // 読みが無い、表記が合わないときは使わない
        assert_eq!(convert("花火", &fake("花火/花火")), "");
        assert_eq!(convert("花火", &fake("花/はな")), "");
    }

    /// 解析が使えるかは PC による。どちらでも、結果は ASCII で固まらないこと。
    #[test]
    fn real_analyzer_is_safe() {
        for s in [
            "私たちのオカルト",
            "夜に駆ける",
            "残酷な天使のテーゼ",
            "初音ミクの消失",
            "千本桜",
            "東京は今日も雨だった",
            "君の名は。",
            "ﾊﾟﾗﾚﾙ世界 feat.初音ミク",
            &"雨".repeat(300),
        ] {
            let r = romanize(s);
            println!("{s} -> {r}");
            assert!(r.chars().all(|c| c == ' ' || c.is_ascii_graphic()), "{r}");
        }
    }
}
