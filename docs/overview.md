# 概要と共通の利用条件

`pi-rag` はPi v3 のセッション履歴を取り込み、関連する記録を検索する。

## 保存先とモデル設定

DB は `%LOCALAPPDATA%\pi_session_rag\pi-rag.db`、設定ファイルは `%LOCALAPPDATA%\pi_session_rag\config.toml` に置きます。

候補抽出には `ruri-v3-130m`、候補の再順位付けには `ruri-v3-reranker-310m` を使います。モデルは事前に任意の場所に用意し、ONNX とトークナイザーのファイルをそれぞれ設定します。

```toml
[embedder]
onnx = 'D:\models\ruri-v3-130m\onnx\model_quantized.onnx'
tokenizer = 'D:\models\ruri-v3-130m\tokenizer.json'

[reranker]
onnx = 'D:\models\ruri-v3-reranker-310m\model_quantized.onnx'
tokenizer = 'D:\models\ruri-v3-reranker-310m\tokenizer.json'
```

## CLI の共通出力

`import` と `search` は、JSON オブジェクトを返します。

| 状況 | 終了コード | 出力先と `status` |
|---|---:|---|
| 正常終了（取り込み対象や検索結果が0件の場合を含む） | `0` | 標準出力に `ok` |
| 一括取り込みが一部成功 | `1` | 標準出力に `partial` |
| 処理失敗（取り込み対象が全件失敗した場合を含む） | `1` | 標準エラーに `error` |
| 引数エラー | `2` | 標準エラーに `error`、コードは `INVALID_ARGUMENT` |

全体エラーは以下の形式です。`details` は補足情報がある場合に含めます。モデルファイルが見つからない場合は `MODEL_FILE_NOT_FOUND` とし、該当する設定項目とパスを示します。自動処理では終了コード、`status`、`error.code`（個別失敗は `failures[].code`）で判定でき、説明用の `message` の文言は固定しません。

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
