export default function Message({ message }) {
  const { role, content, sources = [], grounded, warning } = message;
  const notFound = role === "assistant" && !grounded && sources.length === 0;
  return (
    <div className={`message ${role} ${notFound ? "not-found" : ""}`}>
      <p>{content}</p>
      {warning && <p className="warning">{warning}</p>}
      {sources.length > 0 && (
        <div className="sources">
          <strong>Sources</strong>
          {sources.map((s, i) => (
            <details key={i}>
              <summary>
                {s.category} ({s.document}, page {s.page}): {s.section}
              </summary>
              <blockquote>{s.snippet}</blockquote>
            </details>
          ))}
        </div>
      )}
    </div>
  );
}
