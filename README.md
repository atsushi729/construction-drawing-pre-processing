# drawmatch

構造図のPDFから柱・梁を検出し、ページをまたいで同じ部材を対応付ける検証用アプリです。

<details>
<summary>解析の流れ（図と簡単な解説）</summary>

処理を図面の画像と中間結果で追いたい場合は、[walkthrough Notebook](notebooks/walkthrough.ipynb)を開いてください。Notebookでは正解データ付きの合成図面を生成して、各段階を実行します。

入力図面の例（切り出し）：

| 伏図：通り芯・柱・梁と符号 | 部材リスト：符号ごとの断面・配筋 |
|:---:|:---:|
| ![通り芯と柱・梁の符号がある伏図の切り出し](docs/images/plan-crop.png) | ![柱の符号と階ごとの寸法・配筋がある部材リストの切り出し](docs/images/member-list-crop.png) |

伏図から部材の位置と符号を読み取り、部材リストに書かれた寸法などと照合します。

```mermaid
flowchart TD
    A[PDF図面] --> B[文字・線・円・矩形を抽出]
    B --> C[表題欄からシートを分類]
    C --> D[通り芯と寸法で位置合わせ・縮尺補正]
    D --> E[各シートの柱・梁と符号を検出]
    D --> F[柱・梁リストを読み取る]
    E --> G[位置を手掛かりにページ間で同じ部材を結合]
    F --> H[符号・寸法・参照先を照合]
    G --> H
    H --> I[部材・出現箇所・矛盾をSQLiteに保存]
    I --> J[検索・HTMLレポート]
```

1. **図面を読む**：PDFから文字と図形を取り出し、表題欄で伏図・軸組図・部材リストなどを分類します。
2. **位置をそろえる**：通り芯と寸法から紙面上の位置を建物の座標に対応付け、シート間の情報で縮尺を補正します。
3. **部材を対応付ける**：各シートの柱・梁と符号を検出し、位置を手掛かりに同じ部材の出現をまとめます。
4. **照合して保存する**：部材リストの符号・寸法や図面参照を確認し、部材と矛盾をSQLiteに保存します。保存結果を検索やHTMLレポートに使います。

</details>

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
