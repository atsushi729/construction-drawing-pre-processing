# drawmatch

構造図のPDFから柱・梁を検出し、ページをまたいで同じ部材を対応付ける検証用アプリです。

## セットアップ

```bash
uv sync
```

`uv` が入っていない場合は、[公式のインストール手順](https://docs.astral.sh/uv/getting-started/installation/)を参照してください。

## PDFを解析する

解析したいPDFを `test_pdfs/` フォルダに入れ、次を実行します。複数のPDFがあれば順番に解析します。

```bash
uv run python -m drawmatch analyze
```

結果はPDFごとに `out/<PDF名>.db` と `out/<PDF名>.html` に保存されます。HTMLはブラウザで、DBはTablePlusのSQLite接続で開けます。

サンプルを試す場合は、`sample/drawings.pdf` を `test_pdfs/` にコピーしてください。

```bash
cp sample/drawings.pdf test_pdfs/
uv run python -m drawmatch analyze
open out/drawings.html
```

## 検索する

```bash
uv run python -m drawmatch search out/drawings.db
```

`検索> ` に次のような語を入力すると、続けて検索できます。終了するには `exit` または `Ctrl-D` を入力します。

| 入力例 | 検索内容 |
|---|---|
| `C3 2F` | 符号C3の2階の部材 |
| `2F X2 Y2` | 2階のX2・Y2にある柱 |
| `3FL Y1 X1-X2` | 指定した位置の梁 |
| `S-05` | シートの部材数、参照先、共有部材のあるシート |

1回だけ検索する場合は、末尾に検索語を付けます。

```bash
uv run python -m drawmatch search out/drawings.db "C3 2F"
```

検索は保存済みのSQLiteデータを使います。BM25や自然文検索は実装していません。

現在はベクターPDF向けのPoCです。スキャン画像のPDFには対応していません。柱・梁・表題欄・部材リストの描き方にも前提があるため、実際の図面では検出結果をレポートで確認してください。

## 開発・評価

```bash
uv run python -m drawmatch generate out/set.pdf out/gt.json --seed 1 --noise realistic
uv run python -m drawmatch analyze out/set.pdf out/graph.db --gt out/gt.json --report out/report.html
uv run pytest -q tests
```
