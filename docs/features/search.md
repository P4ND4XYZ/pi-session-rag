# 履歴の検索

`pi-rag search "<query>" [--limit <件数>]` は、取り込み済みの履歴のうち、ユーザー発言（`user`）とアシスタント回答（`assistant`）の本文の断片だけを読み取り専用で検索します。クエリは空や空白だけではない文字列を引数で渡します。`--semantic` オプションはありません。意味の近い断片と、クエリをそのまま含む断片を合わせて最大30件の候補を選び、リランカーで順位を付けます。文字列一致は、ファイル名やエラーコードなどを探すのに役立ちます。

同じ埋め込み ID を共有する断片は、セッションをまたいでも、検索対象のうち DB 内の断片 ID が最も小さいものだけを代表として扱います。類似度の計算や文字列一致の判定、候補の選出より前に重複を除くため、残りの断片は候補枠を消費せず、結果の出典も代表の断片になります。埋め込み ID が異なれば、ベクトルの値が同じでも別の断片として扱います。

返す件数の上限は既定で10件、`--limit` で1〜30件を指定できます。範囲外は `INVALID_ARGUMENT` です。同じエントリの断片を1件にまとめてから上限を適用します。まとめた後の結果が上限に満たなければ、返す件数は上限より少なくなります。

## 出力

正常時の `results` は、`reranker_logit` の高い順に並んだ0件以上の結果の配列です。同じ Pi セッション ID とエントリ ID の組は1件だけ返し、複数の断片が候補に入ったときは最上位の断片を抜粋として返します。

```json
{
  "status": "ok",
  "results": [
    {
      "pi_session_id": "session-1",
      "pi_entry_id": "entry-7",
      "source_path": "D:/pi-history/session-1.jsonl",
      "kind": "user",
      "snippet": "database is locked というエラーが出ました。",
      "cosine_similarity": 0.57,
      "reranker_logit": 3.2
    },
    {
      "pi_session_id": "session-1",
      "pi_entry_id": "entry-8",
      "source_path": "D:/pi-history/session-1.jsonl",
      "kind": "assistant",
      "snippet": "同時に開いていた接続を閉じてから再試行します。",
      "cosine_similarity": 0.68,
      "reranker_logit": -1.7
    }
  ]
}
```

`pi_session_id` と `pi_entry_id` は Pi の元セッションと元エントリの ID、`source_path` は取り込み元のファイルパス、`snippet` は元の本文の抜粋です。`kind` は `user` または `assistant` で、`tool_name` は返しません。

`cosine_similarity` と `reranker_logit` はどちらも必須の有限な JSON 数値で、クエリと `snippet` に採用した同じ断片の組に対応します。`cosine_similarity` は正規化済みの埋め込み同士の内積で、順位は決めません。`reranker_logit` はリランカーの生のロジットで、負の値も確率に変換せずそのまま返します。従来の `score` キーは返しません。リランカーのロジットが非有限なら `MODEL_ERROR` を返します。

DB に検索対象の断片がなければ、[取り込む記録](import.md#取り込む記録) のうち検索対象外の断片がある場合も含め、モデルやその設定を使わずに `{"status":"ok","results":[]}` を返します。検索対象の断片がある場合は `reranker_logit` の下限を設けないため、クエリと無関係な結果が返ることもあります。DB が存在しなければ空の結果ではなく `DB_NOT_FOUND` を返し、DB は作成しません。それ以外の共通エラーの形式は [概要と共通の利用条件](../overview.md) に従います。
