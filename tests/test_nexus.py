import unittest
from unittest.mock import Mock, patch

import numpy as np

from core.agent import GenerationAgent, NEXUSAgent
from core.document_store import KnowledgeStore, VectorStore
from utils.document_parser import DocumentProcessor, create_text_chunks


class TestVectorStore(unittest.TestCase):
    def setUp(self):
        self.store = VectorStore("test_collection")

    def test_initialization(self):
        self.assertEqual(self.store.collection_name, "test_collection")

    @patch("core.document_store.get_document_embeddings")
    def test_add_documents(self, mock_embeddings):
        mock_embeddings.return_value = np.array([[1.0, 0.0]])
        ids = self.store.add_documents(["A test document"])

        self.assertEqual(len(ids), 1)
        self.assertEqual(self.store.count_documents(), 1)

    @patch("utils.embedding.embed_text")
    @patch("core.document_store.get_document_embeddings")
    def test_query_returns_document(self, mock_embeddings, mock_embed):
        mock_embeddings.return_value = np.array([[1.0, 0.0]])
        mock_embed.return_value = np.array([1.0, 0.0])
        self.store.add_documents(["A test document"])

        documents, distances, metadata = self.store.query("test")

        self.assertEqual(documents, ["A test document"])
        self.assertEqual(len(distances), 1)
        self.assertEqual(metadata[0]["text"], "A test document")


class TestKnowledgeStore(unittest.TestCase):
    def test_default_collections_exist(self):
        store = KnowledgeStore()
        self.assertIn("ai_ml", store.collections)
        self.assertIn("psychology", store.collections)
        self.assertIn("development", store.collections)


class TestDocumentProcessor(unittest.TestCase):
    def test_detects_and_parses_html(self):
        import tempfile

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".html", encoding="utf-8"
        ) as file:
            file.write("<html><body><p>Useful &amp; readable</p></body></html>")
            file.flush()
            text, file_type = DocumentProcessor().parse(file.name)

        self.assertEqual(file_type, "HTML")
        self.assertIn("Useful & readable", text)

    def test_parses_quoted_csv_fields(self):
        import tempfile

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".csv", encoding="utf-8", newline=""
        ) as file:
            file.write('title,description\nExample,"comma, inside field"\n')
            file.flush()
            text, file_type = DocumentProcessor().parse(file.name)

        self.assertEqual(file_type, "CSV")
        self.assertIn("comma, inside field", text)

    def test_chunks_at_sentence_boundary_without_crashing(self):
        text = ("A" * 60) + "." + ("B" * 180)

        chunks = create_text_chunks(text, chunk_size=100, overlap=10)

        self.assertTrue(chunks)
        self.assertTrue(chunks[0].endswith("."))
        self.assertTrue(all(chunks))

    def test_rejects_invalid_chunk_sizes(self):
        with self.assertRaises(ValueError):
            create_text_chunks("text", chunk_size=10, overlap=10)


class TestNEXUSAgent(unittest.TestCase):
    @patch("core.agent.ollama.chat")
    def test_run_with_default_collections(self, mock_chat):
        def fake_chat(model, messages):
            if "Reply with exactly YES or NO" in messages[0]["content"]:
                content = "NO"
            else:
                content = "Generated test response"
            return {"message": {"content": content}}

        mock_chat.side_effect = fake_chat
        agent = NEXUSAgent()

        results = agent.run("test", n_results=1)

        self.assertIn("ai_ml", results)
        self.assertIn("psychology", results)
        self.assertIn("development", results)
        self.assertTrue(all(isinstance(answer, str) for answer in results.values()))

    @patch("core.agent.ollama.chat")
    def test_generation_without_documents_uses_general_prompt(self, mock_chat):
        retrieval_agent = Mock()
        retrieval_agent.retrieve.return_value = ([], [], [])
        mock_chat.return_value = {
            "message": {"content": "A general answer"}
        }

        answer, source = GenerationAgent(retrieval_agent).generate_with_source(
            "What is photosynthesis?",
            "ai_ml"
        )

        self.assertEqual(answer, "A general answer")
        self.assertEqual(source, "LLM only")
        messages = mock_chat.call_args.kwargs["messages"]
        self.assertIn("general-purpose assistant", messages[0]["content"])
        self.assertEqual(messages[1]["content"], "What is photosynthesis?")

    @patch("core.agent.ollama.chat")
    def test_distant_documents_fall_back_to_general_prompt(self, mock_chat):
        retrieval_agent = Mock()
        retrieval_agent.retrieve.return_value = (
            ["A document about unrelated cooking topics."],
            [0.91],
            [{}],
        )
        mock_chat.return_value = {
            "message": {"content": "A general answer"}
        }

        answer, source = GenerationAgent(retrieval_agent).generate_with_source(
            "How does human memory work?",
            "psychology"
        )

        self.assertEqual(answer, "A general answer")
        self.assertEqual(source, "LLM only")
        messages = mock_chat.call_args.kwargs["messages"]
        self.assertIn("general-purpose assistant", messages[0]["content"])
        self.assertNotIn("unrelated cooking", str(messages))

    @patch("core.agent.ollama.chat")
    def test_related_but_insufficient_documents_use_llm_only(self, mock_chat):
        retrieval_agent = Mock()
        retrieval_agent.retrieve.return_value = (
            ["Psychology studies memory and cognition."],
            [0.4],
            [{}],
        )
        mock_chat.side_effect = [
            {"message": {"content": "NO"}},
            {"message": {"content": "Cognitive therapy is a talking therapy."}},
        ]

        answer, source = GenerationAgent(retrieval_agent).generate_with_source(
            "What is cognitive therapy?",
            "psychology"
        )

        self.assertEqual(answer, "Cognitive therapy is a talking therapy.")
        self.assertEqual(source, "LLM only")
        final_messages = mock_chat.call_args.kwargs["messages"]
        self.assertEqual(final_messages[1]["content"], "What is cognitive therapy?")

    @patch("core.agent.ollama.chat")
    def test_relevant_documents_use_rag_and_announce_source(self, mock_chat):
        retrieval_agent = Mock()
        retrieval_agent.retrieve.return_value = (
            ["Psychology studies memory and cognition."],
            [0.4],
            [{}],
        )
        mock_chat.side_effect = [
            {"message": {"content": "YES"}},
            {"message": {"content": "A grounded answer"}},
        ]

        answer, source = GenerationAgent(retrieval_agent).generate_with_source(
            "How does human memory work?",
            "psychology"
        )

        self.assertEqual(answer, "A grounded answer")
        self.assertEqual(source, "LLM + RAG")
        messages = mock_chat.call_args.kwargs["messages"]
        self.assertIn("Psychology studies memory", str(messages))


if __name__ == "__main__":
    unittest.main()
