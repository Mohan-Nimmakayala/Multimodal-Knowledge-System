# Stage 16 — Conversational Assistant & Conversation History

## 1. Stage 16 Objective
Add a persistent, scope-bound, multi-turn conversational layer on top of the existing RAG pipeline while preserving documentary evidence grounding, per-message citation provenance, and workspace/collection isolation.

## 2. Conversation & Message Data Models (`src/services/conversation_service.py`)
- **Storage Layout:** Per-conversation atomic JSON files under `data/conversations/<conversation_id>.json` plus a lightweight `data/conversations/index.json` for fast listing without loading all message histories.
- **Conversation Fields:** `conversation_id`, `title`, `created_at`, `updated_at`, `workspace_id`, `scope_type`, `collection_id`, `metadata_filters`, `answer_style` (`balanced`, `concise`, `detailed`, `structured`), `messages`.
- **Message Fields:** `message_id` (deduplicated), `conversation_id`, `role`, `content`, `created_at`, `original_question`, `contextualized_query`, `retrieval_scope`, `citations` (self-contained snapshot with `file_id`, `version_id`, `file_name`, `page_number`/`section_path`/`table_index`/`row_start`/`row_end`/`image_name`), `answer_mode`, `retrieval_status_label`, `status`.
- **Deletion & History Clearing:** `delete_conversation()` removes only conversation files (never documents, vectors, or workspaces). `clear_conversation_history()` clears messages while preserving scope and settings.

## 3. Follow-Up Contextualization & Context Window (`src/services/conversation_context.py`)
- **Bounded Window:** `build_bounded_context()` caps recent turns by `CONVERSATION_MAX_CONTEXT_MESSAGES=8` and `CONVERSATION_MAX_CONTEXT_CHARS=12000`.
- **Follow-Up Detection:** `classify_follow_up()` skips LLM contextualization for standalone and exact-identifier queries; for `follow_up` and `reformat` turns, `contextualize_follow_up()` invokes local `qwen3.5:4b` (`think: false`, JSON schema) while preserving all exact technical identifiers and falling back safely to `original_question` on errors.
- **Original Question Preservation:** `original_question` is always stored in the transcript and passed to `AnswerGenerator`, while `contextualized_query` is used internally for retrieval + Stage 11 query refinement.

## 4. Conversational Answer Generation & Styles (`src/qa/answer_generator.py`, `src/services/question_service.py`)
- `AnswerGenerator.generate_answer()` separates `Conversation Context` (for reference resolution ONLY) from `Supplied Evidence` (sole source for factual claims and `[C#]` citations), preserving strict citation validation and abstention.
- Supports user-selectable `answer_style_preference`: `balanced`, `concise`, `detailed`, `structured`.

## 5. Live Multi-Turn Verification (`qwen3.5:4b`, `ws_default` → `col_default`)
1. Turn 1 (`"Explain the differences between abstract classes and interfaces in Java."`) → `standalone`, `llm_generated`, cites `Page 2, 81, 44` (`24,633 ms`).
2. Turn 2 (`"What are their advantages?"`) → `follow_up`, `llm_generated`, cites `Page 82, 48, 111, 99` (`30,741 ms`).
3. Turn 3 (`"What are their limitations?"`) → `follow_up`, `insufficient_evidence` abstention (`29,177 ms`).
4. Turn 4 (`"Can you put the differences in a table?"`) → `reformat` (`req_ctx=True`), contextualized to `"Explain the differences between abstract classes and interfaces in Java using a table format."`, `llm_generated`, cites `Page 2, 81, 44, 80` (`34,987 ms`).
5. Turn 5 (`"Which one is more suitable when I need to define a contract?"`) → `follow_up`, `llm_generated`, cites `Page 44, 82, 68, 96` (`32,891 ms`).
6. Turn 6 (`"What is the exact release date of Java 99?"`) → `standalone`, `insufficient_evidence` abstention (`8,929 ms`).

## 6. Known Limitations
- Pronouns in short follow-ups (e.g., Turn 2/3) rely on `Conversation Context` inside `AnswerGenerator` when `contextualize_follow_up` returns `requires_context=false`, whereas explicit reformat requests (Turn 4) rewrite the retrieval query.
- Cross-conversation user memory and rolling LLM summaries are intentionally excluded.
