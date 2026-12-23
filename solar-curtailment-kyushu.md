# solar_curtailment_kyushu スライド資料 マニュアル

太陽光の出力制御（カーテイルメント）が天気・曜日・季節で説明できるかを検証した結果
（[README.md](README.md)）を、スライド資料（pptx）にまとめる手順。2026-10-16 追加。

---

## 成果物

| ファイル | 作り方 | 特徴 |
|---------|--------|------|
| `slides.md` | 手書き（Marp記法） | スライド原稿（全15枚）。Marp版pptxの元 |
| `太陽光出力制御_九州沖縄検証_marp.pptx` | Marp CLIで変換 | スライド全体が画像（編集不可）。見た目はMarpのテーマ |
| `太陽光出力制御_九州沖縄検証_claude.pptx` | Claude（pptxgenjs）で生成 | 全17枚。表・グラフが編集可能。配色・レイアウトをスライドごとに設計。Marp版に加え「ユーザー指摘による訂正一覧」（CORRECTIONS_LOG.mdの表、2枚）を収録 |

構成（Marp版は全15枚。Claude版は「AMGSDSの限界」の後に訂正一覧2枚を加えた全17枚）: タイトル／問いと結論／九州vs沖縄比較／制御日判定バグの訂正／晴天と制御／季節別の土日割合／
日照vs全天日射量／ロジスティック回帰／AUC改善の流れ／点より面／低日射量の要因／前日vs当日／AMGSDSの限界／（Claude版のみ）ユーザー指摘による訂正一覧(1/2・2/2)／限界と今後／まとめ

---

## Marp版の作り方

```bash
cd solar_curtailment_kyushu
npx @marp-team/marp-cli slides.md --pptx --allow-local-files -o 太陽光出力制御_九州沖縄検証_marp.pptx
```

- 画像（`results/figs/`）をローカル参照するため `--allow-local-files` が必須。
- 変換にはChromeが使われる（インストール済みであること）。
- 図のサイズは `![h:480](...)` のように高さで指定する。

## Claude版（pptxgenjs）の作り方

1. 作業用ディレクトリで `npm install pptxgenjs` を実行する。
2. 生成スクリプトでテーマ・レイアウトを定義し、スライドを組み立てて `writeFile` で出力する。
3. 出力後にテーマ色を適用し、検証（`validate.py`）とLibreOfficeでの画像化で目視確認する。

### ハマりどころ

- **複数の書式（太字混在）を含む箇条書きで、pptxgenjsが段落の途中に不正な `<a:pPr>`（buNone）を出力する**。
  箇条書きの「・」が消え、PowerPointでも問題になる恐れがある。生成後にZIP内のslide XMLから
  `</a:r>` の直後の `<a:pPr>…</a:pPr>` を取り除いて対処した。
- テーマ色の適用に `jszip` が必要。`NODE_PATH` を作業ディレクトリの `node_modules` に向けて実行する。
- 図の縦横比は元画像から計算して指定する（歪み防止）。

---

## 数値の扱い

- 数値は2026-10-01の「制御日判定バグ」訂正後のもの（九州715日・沖縄44日）。
- 最終的な出力制御の判断は電力会社の公式発表を参照する旨を、まとめスライドに明記している。

## Claude モデルを最新版に更新（2026-12-23）
- `src/forecast_narrative.py` の `MODEL` を `claude-sonnet-5` → `claude-sonnet-5-6`（API直呼びのため固定IDで更新・動作未確認）。
