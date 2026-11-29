# 履歴の検索

`pi-rag search "<query>" [--limit <件数>]` は、取り込み済みの履歴を読み取り専用で検索します。クエリは空や空白だけではない文字列を引数で渡します。`--semantic` オプションはありません。日本語の言い換えに加え、ファイル名やエラーコードなどの文字列一致も候補を探すのに使います。

返す件数の上限は既定で10件、`--limit` で1〜30件を指定できます。範囲外は `INVALID_ARGUMENT` です。同じエントリの断片を1件にまとめてから上限を適用します。まとめた後の結果が上限に満たなければ、返す件数は上限より少なくなります。

## 出力

正常時の `results` は、関連度順に並んだ0件以上の結果の配列です。同じ Pi セッション ID とエントリ ID の組は1件だけ返し、複数の断片がヒットしたときは最上位の断片を抜粋として返します。

```json
{
  "status": "ok",
  "results": [
    {
      "pi_session_id": "session-1",
      "pi_entry_id": "entry-7",
      "source_path": "D:/pi-history/session-1.jsonl",
      "kind": "toolResult",
      "snippet": "error: database is locked",
      "tool_name": "bash"
    },
    {
      "pi_session_id": "session-1",
      "pi_entry_id": "entry-8",
      "source_path": "D:/pi-history/session-1.jsonl",
      "kind": "assistant",
      "snippet": "同時に開いていた接続を閉じてから再試行します。"
    }
  ]
}
```

`pi_session_id` と `pi_entry_id` は Pi の元セッションと元エントリの ID、`source_path` は取り込み元のファイルパス、`snippet` は元の本文の抜粋です。`kind` は [取り込む記録](import.md#取り込む記録) に示した7値（`user`、`assistant`、`toolResult`、`bashExecution`、`branch_summary`、`compaction`、`custom_message`）のいずれかです。`tool_name` は `toolResult` の場合にだけ含め、他の種類では `null` にせずキーを省略します。

該当する記録がなければ、無関係なクエリの場合も含め、`{"status":"ok","results":[]}` を返せます。DB が存在しなければ空の結果ではなく `DB_NOT_FOUND` を返し、DB は作成しません。それ以外の共通エラーの形式は [概要と共通の利用条件](../overview.md) に従います。
