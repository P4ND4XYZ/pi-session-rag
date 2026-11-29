# 概要と共通の利用条件

`pi-rag` は、Windows 上で Pi v3 のセッション履歴を取り込み、日本語のクエリで関連する記録とその出典を探す CLI です。初版は検索結果を返すまでとし、回答の生成は行いません。

## 保存先とモデル設定

DB は `%LOCALAPPDATA%\pi_session_rag\pi-rag.db`、設定ファイルは `%LOCALAPPDATA%\pi_session_rag\config.toml` に置きます。作業ディレクトリが変わっても同じ設定と DB を使います。

候補抽出には `ruri-v3-130m`、候補の再順位付けには `ruri-v3-reranker-310m` を使います。モデルは事前に任意の場所に用意し、ONNX とトークナイザーのファイルをそれぞれ設定します。

```toml
[embedder]
onnx = 'D:\models\ruri-v3-130m\onnx\model_quantized.onnx'
tokenizer = 'D:\models\ruri-v3-130m\tokenizer.json'

[reranker]
onnx = 'D:\models\ruri-v3-reranker-310m\model_quantized.onnx'
tokenizer = 'D:\models\ruri-v3-reranker-310m\tokenizer.json'
```

相対パスは `config.toml` のあるディレクトリが基準です。取り込みも検索もオフラインで動作し、モデルのダウンロードや履歴・クエリの外部送信は行いません。

モデルを変更するときは利用者が DB を作り直し、元の JSONL から再取り込みします。モデル変更の検出や DB の自動再構築は行いません。モデルを移動して設定のパスだけを変えた場合は、DB の作り直しは不要です。

検索対象として取り込んだ本文は、長文を検索用に分割しても全文をローカルの SQLite に保存します。元の JSONL を移動・削除しただけでは、取り込み済みの履歴は消えません。ツール出力に含まれていた秘密情報も DB に残り得ます。

## CLI の共通出力

`import` と `search` は、1回の実行につき次のいずれか一方の出力先に JSON オブジェクトを1つ返します。進捗ログは混ぜません。`--help` は例外で、人向けのテキストです。

| 状況 | 終了コード | 出力先と `status` |
|---|---:|---|
| 正常終了（取り込み対象や検索結果が0件の場合を含む） | `0` | 標準出力に `ok` |
| 一括取り込みが一部成功 | `1` | 標準出力に `partial` |
| 処理失敗（取り込み対象が全件失敗した場合を含む） | `1` | 標準エラーに `error` |
| 引数エラー | `2` | 標準エラーに `error`、コードは `INVALID_ARGUMENT` |

全体エラーは次の形式です。`details` は補足情報がある場合に含めます。モデルファイルが見つからない場合は `MODEL_FILE_NOT_FOUND` とし、該当する設定項目とパスを示します。自動処理では終了コード、`status`、`error.code`（個別失敗は `failures[].code`）で判定でき、説明用の `message` の文言は固定しません。

```json
{
  "status": "error",
  "error": {
    "code": "MODEL_FILE_NOT_FOUND",
    "message": "リランカーの ONNX ファイルが見つかりません。",
    "details": {
      "setting": "reranker.onnx",
      "path": "D:/models/ruri-v3-reranker-310m/model_quantized.onnx"
    }
  }
}
```
