import { useEffect, useRef, useState } from "react";
import { askQuestion } from "./api.js";
import Message from "./components/Message.jsx";

const SUGGESTIONS = [
  "What is the minimum fixed deposit amount?",
  "My UPI payment failed but money was debited. What now?",
  "What are the personal loan foreclosure charges?",
  "What do I need for Video KYC?",
  "Does FinBase offer a 30-year home loan?",
];

export default function App() {
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const bottom = useRef(null);

  useEffect(() => {
    bottom.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, loading]);

  async function send(text) {
    const question = text.trim();
    if (!question || loading) return;
    const history = messages.slice(-6).map((m) => ({ role: m.role, content: m.content.slice(0, 2000) }));
    setMessages((m) => [...m, { role: "user", content: question }]);
    setInput("");
    setError("");
    setLoading(true);
    try {
      const data = await askQuestion(question, history);
      setMessages((m) => [...m, { role: "assistant", content: data.answer, ...data }]);
    } catch (e) {
      setError(e.message);
      setMessages((m) => m.slice(0, -1));
      setInput(question);
    } finally {
      setLoading(false);
    }
  }

  return (
    <main>
      <header>
        <div>
          <h1>FinBase Support</h1>
          <p>Answers from FinBase policy documents, with sources</p>
        </div>
        {messages.length > 0 && (
          <button className="secondary" onClick={() => setMessages([])} disabled={loading}>
            New chat
          </button>
        )}
      </header>

      <section className="chat" aria-live="polite">
        {messages.length === 0 && (
          <div className="suggestions">
            <p>Ask about deposits, UPI, credit cards, savings, personal loans or KYC.</p>
            {SUGGESTIONS.map((s) => (
              <button key={s} className="secondary" onClick={() => send(s)}>
                {s}
              </button>
            ))}
          </div>
        )}
        {messages.map((m, i) => (
          <Message key={i} message={m} />
        ))}
        {loading && <p className="loading">Searching the documents…</p>}
        <div ref={bottom} />
      </section>

      {error && <p className="error" role="alert">{error}</p>}

      <form
        onSubmit={(e) => {
          e.preventDefault();
          send(input);
        }}
      >
        <input
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder="Ask your question…"
          aria-label="Your question"
          maxLength={500}
        />
        <button disabled={loading || !input.trim()}>Send</button>
      </form>
    </main>
  );
}
