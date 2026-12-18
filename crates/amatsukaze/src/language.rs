//! Shallow Japanese form checks applied independently of similarity.
//! A matching subject does not supply a missing date, unit or property.
use crate::envelope::{key, normalize};
use regex::{Regex, RegexSet};
use std::{collections::HashSet, sync::LazyLock};

pub fn terms(s: &str) -> HashSet<String> {
    let s = normalize(s);
    let s=re!(r"覚えて|について|ください|でしょうか|ですか|でしたか|だっけ|何だ|教えて|以前|前に|私の|もう一度|確認して").replace_all(&s," ");
    let mut out = HashSet::new();
    for chunk in re!(r"[一-龥ぁ-んァ-ヺー]+|[a-z0-9_.-]+").find_iter(&s) {
        let chars: Vec<_> = chunk.as_str().chars().collect();
        out.extend(chars.windows(2).map(|cs| cs.iter().collect::<String>()));
        out.extend(
            chars
                .into_iter()
                .filter(|c| ('一'..='龥').contains(c))
                .map(|c| c.to_string()),
        );
    }
    out
}
pub fn focus(s: &str) -> String {
    let normalized = s
        .chars()
        .map(|c| match c {
            '！'..='～' => char::from_u32(c as u32 - 0xfee0).unwrap_or(c),
            _ => c,
        })
        .collect::<String>();
    let text=re!(r"以前|もう一度|だっけ|覚えて(?:いる|る)?|思い出して|教えて|[?？。、!！]|前に|(?:でした|です)か|確認して")
        .replace_all(&normalized,"");
    if text.trim().is_empty() {
        "?".into()
    } else {
        text.trim().into()
    }
}
static ATTR: LazyLock<RegexSet> = LazyLock::new(|| {
    RegexSet::new([
    r"色|カラー|配色",
    r"場所|会場|所在地|住所|住[まむん]|どこ|置き場|保存先|位置|出身|しまった|駅|行き先|生まれ育った|にあ[りる]|会議室|経由地",
    r"時刻|時間|何時|何分|長さ|開始|開場|[〇一二三四五六七八九十0-9][時分秒]",
    r"曜日|日付|何月|何日|[月火水木金土日]曜|[0-9一二三四五六七八九十]+月|締切|期限|出発日|開催日|誕生日",
    r"何人|件数|枚数|人数|何[個枚件冊台名]|データ数|台数|定員|ページ|[0-9一二三四五六七八九十]+[件個枚冊]",
    r"値段|価格|いくら|円|費用|金額|予算",
    r"呼び名|名前|名称|なんて呼|名付け|なんていう|コードネーム|タイトル|題名",
    r"何語|言語|語で|プログラミング言語",
    r"誰|だれ|担当|相手|代表|責任者|宛先|リーダー|人の名前|宛て|送付先|主役|主人公",
    r"形式|フォーマット|拡張子",r"交通手段|通勤|乗り物|何で行",
    r"幅|横幅|横の長さ",r"高さ|背丈|身長",r"質量|重さ|体重|重量",
    r"(?i)容量|メモリ|RAM|何ギガ",r"型番|バージョン|版番号",r"頻度|毎回|どのくらいの間隔",
    r"(?i)OS\b|基本ソフト|オペレーティングシステム|Linux|MacOS|Windows",
    r"電力|ワット",r"ポート|接続番号",r"連絡先|電話番号|内線",r"メーカー|製造元|ブランド",
    r"電圧|ボルト",r"(?i)速度|速さ|時速|テンポ|BPM",r"目的|理由|なぜ|どうして"
]).expect("attributes")
});
static CONTRAST: LazyLock<Vec<RegexSet>> = LazyLock::new(|| {
    let groups: &[&[&str]] = &[
        &["朝食|朝ごはん", "昼食|昼ごはん|お昼", "夕食|夕飯|晩ごはん"],
        &["兄|お兄", "姉|お姉", "妹", "弟", "母|お母", "父|お父"],
        &["(?i)横軸|X軸", "(?i)縦軸|Y軸"],
        &["好き|好み|好む", "嫌い|苦手"],
        &["訓練|学習", "試験|テスト|評価"],
        &["本番", "開発|デバッグ"],
        &["開始|出発|発車|分発|始ま|開演", "終了|到着|終わ|戻る"],
        &["昨日|前日", "今日|本日", "明日|翌日", "あさって|明後日"],
        &["月曜", "火曜", "水曜", "木曜", "金曜", "土曜", "日曜"],
        &["午前|朝", "午後|昼過ぎ", "夜|深夜"],
        &["今週", "来週", "先週"],
        &["今月", "来月", "先月"],
        &["変更前|古い|旧版", "変更後|最新|新しい|新版"],
        &["上限|最大", "下限|最小"],
        &["左", "右"],
        &["往路|行きの", "復路|帰りの"],
        &["屋内|室内", "屋外|室外"],
        &["昼間|日中", "夜間|深夜"],
    ];
    groups
        .iter()
        .map(|set| RegexSet::new(*set).expect("contrasts"))
        .collect()
});
fn mask(set: &RegexSet, s: &str) -> u32 {
    set.matches(s).into_iter().fold(0, |a, i| a | (1 << i))
}
fn family(s: &str) -> HashSet<String> {
    re!(r"両親|祖父|祖母|兄|姉|弟|妹|母|父|娘|息子|いとこ|従兄|従姉")
        .find_iter(&s.replace("姉妹作", ""))
        .map(|m| m.as_str().into())
        .collect()
}
pub fn compare(q: &str, d: &str) -> [f64; 3] {
    let a = mask(&ATTR, q);
    let b = mask(&ATTR, d);
    let mut conflict = a != 0 && b != 0 && (a & b) == 0;
    conflict |= CONTRAST.iter().any(|set| {
        let x = mask(set, q);
        if x == 0 {
            return false;
        }
        let y = mask(set, d);
        y != 0 && x & y == 0
    }) || family(q) != family(d);
    if re!(r"何時|時刻").is_match(q)
        && re!(r"[一二三四五六七八九十0-9]+分").is_match(d)
        && !re!(r"時刻|[一二三四五六七八九十0-9]+時(?:[^間]|$)").is_match(d)
    {
        conflict = true;
    }
    [
        f64::from(a & b != 0),
        f64::from(conflict),
        f64::from(a != 0 && b == 0),
    ]
}
static FIELDS: LazyLock<Vec<(Regex, Regex)>> = LazyLock::new(|| {
    [
    (r"何色|どんな色|色は何",r"色|カラー|赤|青|黄|緑|橙|紫|黒|白|藍|茜|紺|茶|ピンク|グレー|#[\da-f]{6}"),
    (r"何時(?:[^間]|$)|時刻",r"[〇零一二三四五六七八九十0-9]+時(?:[^間]|$)|\d{1,2}:\d{2}|朝|昼|夕|深夜|正午|午前|午後|時刻"),
    (r"何曜|曜日は",r"[月火水木金土日]曜|[月火水木金土日][・〜]"),
    (r"何月|何日(?:[^間]|$)|いつ|日程|締[切め]|期限",r"週|曜|月|日|年|[一二三四五六七八九十0-9]時|朝|夜|午[前後]|夕|今度|\d{1,2}[:/]\d{1,2}"),
    (r"いくら|金額|価格|料金|予算|値段|費用|代金",r"円|ドル|ユーロ|無料|有料|無償|予算|費用|[¥$€]"),
    (r"どこ|所在地|場所は|どの駅",r"場所|所在地|会場|保管|保存先|に置|置き|住所|住[むまん]|出身|駅|にあ[りる]|[都道府県市町村階室]|にしま|に入れ"),
    (r"何語|言語",r"語|言語|[a-z][a-z+#]{1,}"),
    (r"名前|名称|呼び名|なんて呼|題名",r"名前|名称|呼び名|といい|と呼|命名|題名|主人公|担当|代表|さん|「|『"),
    (r"形式|拡張子|フォーマット",r"形式|拡張子|フォーマット|[a-z]{2,}\d*"),
    (r"なぜ|どうして|理由は",r"から|ため|理由|なので|ので|というわけ"),
].into_iter().map(|(q,d)|(Regex::new(q).expect("field"),Regex::new(d).expect("value"))).collect()
});
fn unit_group(s: &str) -> &str {
    match s {
        "ページ" => "枚",
        "人" => "名",
        "パーセント" => "%",
        "メートル" => "m",
        "キロメートル" => "km",
        "グラム" => "g",
        "リットル" => "l",
        "ミリメートル" => "mm",
        "センチメートル" => "cm",
        "℃" => "度",
        "秒間" => "秒",
        "分間" => "分",
        "か月" => "ヶ月",
        other => other,
    }
}
fn missing_unit(q: &str, d: &str) -> bool {
    let ask = re!(
        r"何(キロメートル|センチメートル|ミリメートル|メートル|リットル|パーセント|グラム|時間|分間|秒間|日間|週間|か月|ヶ月|年間|ページ|[台枚冊個本匹着足名人件段面問点曲秒回円歳階倍割度組箱分時%℃]|[a-z]+(?:/[a-z]+)?)"
    );
    let number = re!(
        r"[\d.〇零一二三四五六七八九十百千万億兆半]+\s*(キロメートル|センチメートル|ミリメートル|メートル|リットル|パーセント|グラム|時間|分間|秒間|日間|週間|か月|ヶ月|年間|ページ|[台枚冊個本匹着足名人件段面問点曲秒回円歳階倍割度組箱分時%℃]|[a-z]+(?:/[a-z]+)?)"
    );
    ask.captures_iter(q).any(|cap| {
        let unit = unit_group(&cap[1]);
        if unit == "時" && re!(r"正午|深夜|\d{1,2}:\d{2}").is_match(d) {
            return false;
        }
        !number
            .captures_iter(d)
            .any(|found| unit_group(&found[1]) == unit)
    })
}
// Longest common contiguous phrase. Operate in characters to avoid slicing
// UTF-8 sequences and cap the quadratic case for long dialogue snippets.
fn trailing(q: &str, d: &str) -> Option<String> {
    let q: Vec<_> = q.chars().take(256).collect();
    let d: Vec<_> = d.chars().take(512).collect();
    let mut scores = vec![0; d.len() + 1];
    let (mut end, mut best) = (0, 0);
    for (i, a) in q.iter().enumerate() {
        for (j, b) in d.iter().enumerate().rev() {
            scores[j + 1] = if a == b { scores[j] + 1 } else { 0 };
            if scores[j + 1] > best {
                best = scores[j + 1];
                end = i + 1;
            }
        }
    }
    (best >= 4).then(|| q[end..].iter().collect())
}
fn related(a: &str, b: &str) -> bool {
    !terms(a).is_disjoint(&terms(b)) || mask(&ATTR, a) & mask(&ATTR, b) != 0
}
pub fn supports(question: &str, document: &str) -> bool {
    let (q, d) = (normalize(question), normalize(document));
    let wanted = focus(&q);
    if missing_unit(&q, &d)
        || FIELDS
            .iter()
            .any(|(ask, supplied)| ask.is_match(&wanted) && !supplied.is_match(&d))
    {
        return false;
    }
    if let Some(rest) = trailing(&wanted, &d) {
        if re!(r"(?:だ|いた|った|する)([一-龥])は何").is_match(&rest)
            && terms(&rest).is_disjoint(&terms(&d))
        {
            return false;
        }
        if let Some(noun) = re!(r"(?:どの|どんな|どれの)([ァ-ヺー一-龥]{2,})")
            .captures(&rest)
            .or_else(|| {
                re!(r"([ァ-ヺー一-龥]{2,})(?:は|って|が)(?:何|なに|どれ|どんな|$)").captures(&rest)
            })
        {
            let a = &noun[1];
            if !matches!(
                a,
                "内容"
                    | "手順"
                    | "作業"
                    | "予定"
                    | "機能"
                    | "設定"
                    | "方法"
                    | "役割"
                    | "結果"
                    | "対象"
            ) && !related(a, &d)
            {
                return false;
            }
        }
    }
    if let (Some((a, field)), Some((b, other))) =
        (key(&q).rsplit_once('の'), key(&d).rsplit_once('の'))
        && !a.is_empty()
        && a == b
        && field != other
        && !related(field, other)
    {
        return false;
    }
    true
}
