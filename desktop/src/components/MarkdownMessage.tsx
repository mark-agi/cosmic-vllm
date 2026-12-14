import React, { useMemo, useState } from "react";
import { IconCheck, IconCopy } from "./Icons";

interface Props {
  content: string;
  isStreaming?: boolean;
}

type Block =
  | { type: "code"; lang: string; code: string }
  | { type: "heading"; level: number; text: string }
  | { type: "hr" }
  | { type: "blockquote"; lines: string[] }
  | { type: "ul"; items: string[] }
  | { type: "ol"; items: string[] }
  | { type: "table"; headers: string[]; rows: string[][] }
  | { type: "paragraph"; lines: string[] };

const KEYWORDS = new Set([
  "def", "class", "return", "import", "from", "as", "if", "elif", "else", "for", "while", "try", "except",
  "finally", "with", "async", "await", "yield", "lambda", "pass", "break", "continue", "raise", "assert",
  "True", "False", "None", "and", "or", "not", "in", "is",
  "function", "const", "let", "var", "export", "default", "interface", "type", "enum", "extends",
  "implements", "new", "this", "super", "switch", "case", "throw", "catch", "typeof", "instanceof",
  "true", "false", "null", "undefined", "void", "public", "private", "protected", "readonly",
  "fn", "pub", "mut", "struct", "impl", "trait", "match", "use", "mod", "crate", "self", "Self",
  "func", "package", "go", "defer", "chan", "select", "range", "map",
  "SELECT", "FROM", "WHERE", "INSERT", "INTO", "VALUES", "UPDATE", "SET", "DELETE", "CREATE", "TABLE",
  "JOIN", "LEFT", "RIGHT", "INNER", "ON", "GROUP", "BY", "ORDER", "LIMIT", "AS", "AND", "OR", "NOT",
  "echo", "sudo", "export", "fi", "then", "done", "esac",
]);

const TYPES = new Set([
  "str", "int", "float", "bool", "dict", "list", "tuple", "set", "bytes", "Any", "Optional", "Union",
  "string", "number", "boolean", "object", "Record", "Promise", "Array", "Map", "Set", "Error", "React",
  "u8", "u16", "u32", "u64", "usize", "i32", "i64", "f32", "f64", "String", "Vec", "Option", "Result",
  "int64", "float64", "byte", "rune", "error", "FastAPI", "Request", "Response",
]);

function highlightCodeLine(line: string, lang: string): React.ReactNode[] {
  const lowLang = (lang || "").toLowerCase();
  const isJson = lowLang === "json" || lowLang === "jsonc";
  const hashComment = ["py", "python", "sh", "bash", "zsh", "shell", "yaml", "yml", "toml", "dockerfile", "ruby", "r"].includes(lowLang);
  const slashComment = ["js", "jsx", "ts", "tsx", "javascript", "typescript", "go", "rust", "rs", "c", "cpp", "cc", "java", "swift", "kotlin", "css", "scss", "jsonc"].includes(lowLang);
  const dashComment = lowLang === "sql";

  const nodes: React.ReactNode[] = [];
  let i = 0;
  let key = 0;
  const n = line.length;

  while (i < n) {
    // Line comments
    if (
      (hashComment && line[i] === "#") ||
      (slashComment && line[i] === "/" && line[i + 1] === "/") ||
      (dashComment && line[i] === "-" && line[i + 1] === "-")
    ) {
      nodes.push(<span key={key++} className="tok-cmt">{line.slice(i)}</span>);
      break;
    }

    // Strings ("...", '...', `...`)
    const ch = line[i];
    if (ch === '"' || ch === "'" || ch === "`") {
      let j = i + 1;
      while (j < n) {
        if (line[j] === "\\") {
          j += 2;
          continue;
        }
        if (line[j] === ch) {
          j += 1;
          break;
        }
        j += 1;
      }
      const token = line.slice(i, j);
      const after = line.slice(j).trimStart();
      if (isJson && ch === '"' && after.startsWith(":")) {
        nodes.push(<span key={key++} className="tok-key">{token}</span>);
      } else {
        nodes.push(<span key={key++} className="tok-str">{token}</span>);
      }
      i = j;
      continue;
    }

    // Decorators (@app.get)
    if (ch === "@" && /[A-Za-z_]/.test(line[i + 1] || "")) {
      let j = i + 1;
      while (j < n && /[A-Za-z0-9_.]/.test(line[j])) j += 1;
      nodes.push(<span key={key++} className="tok-fn">{line.slice(i, j)}</span>);
      i = j;
      continue;
    }

    // Numbers
    if (/[0-9]/.test(ch) && (i === 0 || !/[A-Za-z0-9_]/.test(line[i - 1]))) {
      let j = i;
      while (j < n && /[0-9a-fA-FxX._]/.test(line[j])) j += 1;
      nodes.push(<span key={key++} className="tok-num">{line.slice(i, j)}</span>);
      i = j;
      continue;
    }

    // Identifiers / keywords / function calls
    if (/[A-Za-z_]/.test(ch)) {
      let j = i + 1;
      while (j < n && /[A-Za-z0-9_]/.test(line[j])) j += 1;
      const word = line.slice(i, j);
      if (KEYWORDS.has(word)) {
        nodes.push(<span key={key++} className="tok-kw">{word}</span>);
      } else if (TYPES.has(word)) {
        nodes.push(<span key={key++} className="tok-typ">{word}</span>);
      } else if (line[j] === "(") {
        nodes.push(<span key={key++} className="tok-fn">{word}</span>);
      } else {
        nodes.push(word);
      }
      i = j;
      continue;
    }

    // Collect plain punctuation/whitespace runs
    let j = i + 1;
    while (
      j < n &&
      !/[A-Za-z0-9_"'`@#/\-]/.test(line[j])
    ) {
      j += 1;
    }
    nodes.push(line.slice(i, j));
    i = j;
  }

  return nodes;
}

const CodeFenceBlock: React.FC<{ lang: string; code: string }> = ({ lang, code }) => {
  const [copied, setCopied] = useState(false);
  const label = (lang || "text").trim();

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(code);
    } catch {
      const ta = document.createElement("textarea");
      ta.value = code;
      ta.style.position = "fixed";
      ta.style.opacity = "0";
      document.body.appendChild(ta);
      ta.select();
      try {
        document.execCommand("copy");
      } catch {
        /* noop */
      }
      document.body.removeChild(ta);
    }
    setCopied(true);
    window.setTimeout(() => setCopied(false), 1800);
  };

  const lines = code.split("\n");

  return (
    <div className="md-code-wrap">
      <div className="md-code-head">
        <span className="md-code-lang">{label}</span>
        <button
          type="button"
          className={`md-copy-btn ${copied ? "is-copied" : ""}`}
          onClick={() => void handleCopy()}
        >
          {copied ? <IconCheck size={12} /> : <IconCopy size={12} />}
          <span>{copied ? "已复制" : "复制代码"}</span>
        </button>
      </div>
      <pre className="md-code-pre">
        <code>
          {lines.map((ln, idx) => (
            <React.Fragment key={idx}>
              {highlightCodeLine(ln, label)}
              {idx < lines.length - 1 ? "\n" : null}
            </React.Fragment>
          ))}
        </code>
      </pre>
    </div>
  );
};

function renderInline(text: string): React.ReactNode[] {
  const out: React.ReactNode[] = [];
  // Order matters: inline code -> links -> bold -> strike -> italic
  const re = /(`[^`\n]+`)|(\[([^\]]+)\]\((https?:\/\/[^\s)]+|mailto:[^\s)]+)\))|(\*\*([^*\n]+)\*\*)|(__([^_\n]+)__)|(~~([^~\n]+)~~)|(\*([^*\n]+)\*)/g;
  let last = 0;
  let key = 0;
  let m: RegExpExecArray | null;
  while ((m = re.exec(text)) !== null) {
    if (m.index > last) {
      out.push(text.slice(last, m.index));
    }
    if (m[1]) {
      out.push(<code key={key++} className="md-inline-code">{m[1].slice(1, -1)}</code>);
    } else if (m[2]) {
      out.push(
        <a key={key++} className="md-link" href={m[4]} target="_blank" rel="noopener noreferrer">
          {m[3]}
        </a>,
      );
    } else if (m[5]) {
      out.push(<strong key={key++}>{renderInline(m[6])}</strong>);
    } else if (m[7]) {
      out.push(<strong key={key++}>{renderInline(m[8])}</strong>);
    } else if (m[9]) {
      out.push(<del key={key++}>{renderInline(m[10])}</del>);
    } else if (m[11]) {
      out.push(<em key={key++}>{renderInline(m[12])}</em>);
    }
    last = re.lastIndex;
  }
  if (last < text.length) {
    out.push(text.slice(last));
  }
  return out;
}

function splitTableRow(line: string): string[] {
  const trimmed = line.trim().replace(/^\|/, "").replace(/\|$/, "");
  return trimmed.split("|").map((c) => c.trim());
}

function isTableSeparator(line: string): boolean {
  const trimmed = line.trim();
  if (!trimmed.includes("|") && !trimmed.includes("-")) return false;
  const cells = splitTableRow(trimmed);
  return cells.length >= 2 && cells.every((c) => /^:?-{2,}:?$/.test(c));
}

function parseMarkdownBlocks(src: string): Block[] {
  const lines = src.replace(/\r\n/g, "\n").split("\n");
  const blocks: Block[] = [];
  let i = 0;
  const n = lines.length;

  while (i < n) {
    const line = lines[i];
    const trimmed = line.trim();

    if (!trimmed) {
      i += 1;
      continue;
    }

    // Fenced code block (supports unclosed fences while streaming)
    const fenceMatch = /^```([A-Za-z0-9_+.#-]*)\s*$/.exec(trimmed);
    if (fenceMatch) {
      const lang = fenceMatch[1] || "text";
      const codeLines: string[] = [];
      i += 1;
      while (i < n && !/^```\s*$/.test(lines[i].trim())) {
        codeLines.push(lines[i]);
        i += 1;
      }
      if (i < n && /^```\s*$/.test(lines[i].trim())) {
        i += 1;
      }
      blocks.push({ type: "code", lang, code: codeLines.join("\n") });
      continue;
    }

    // Horizontal rule
    if (/^(?:---|\*\*\*|___)\s*$/.test(trimmed)) {
      blocks.push({ type: "hr" });
      i += 1;
      continue;
    }

    // Heading
    const headingMatch = /^(#{1,4})\s+(.+)$/.exec(trimmed);
    if (headingMatch) {
      blocks.push({ type: "heading", level: headingMatch[1].length, text: headingMatch[2].trim() });
      i += 1;
      continue;
    }

    // GFM Table
    if (line.includes("|") && i + 1 < n && isTableSeparator(lines[i + 1])) {
      const headers = splitTableRow(line);
      const rows: string[][] = [];
      i += 2;
      while (i < n && lines[i].trim() && lines[i].includes("|")) {
        rows.push(splitTableRow(lines[i]));
        i += 1;
      }
      blocks.push({ type: "table", headers, rows });
      continue;
    }

    // Blockquote
    if (/^>\s?/.test(trimmed)) {
      const quoteLines: string[] = [];
      while (i < n && /^>\s?/.test(lines[i].trim())) {
        quoteLines.push(lines[i].trim().replace(/^>\s?/, ""));
        i += 1;
      }
      blocks.push({ type: "blockquote", lines: quoteLines });
      continue;
    }

    // Unordered list
    if (/^[-*+]\s+/.test(trimmed)) {
      const items: string[] = [];
      while (i < n && /^\s*[-*+]\s+/.test(lines[i])) {
        items.push(lines[i].replace(/^\s*[-*+]\s+/, ""));
        i += 1;
      }
      blocks.push({ type: "ul", items });
      continue;
    }

    // Ordered list
    if (/^\d+\.\s+/.test(trimmed)) {
      const items: string[] = [];
      while (i < n && /^\s*\d+\.\s+/.test(lines[i])) {
        items.push(lines[i].replace(/^\s*\d+\.\s+/, ""));
        i += 1;
      }
      blocks.push({ type: "ol", items });
      continue;
    }

    // Paragraph (stop at next block delimiter)
    const paraLines: string[] = [];
    while (i < n) {
      const cur = lines[i];
      const curTrim = cur.trim();
      if (!curTrim) break;
      if (
        /^```/.test(curTrim) ||
        /^(#{1,4})\s+/.test(curTrim) ||
        /^(?:---|\*\*\*|___)\s*$/.test(curTrim) ||
        /^>\s?/.test(curTrim) ||
        /^[-*+]\s+/.test(curTrim) ||
        /^\d+\.\s+/.test(curTrim) ||
        (cur.includes("|") && i + 1 < n && isTableSeparator(lines[i + 1]))
      ) {
        break;
      }
      paraLines.push(cur);
      i += 1;
    }
    if (paraLines.length > 0) {
      blocks.push({ type: "paragraph", lines: paraLines });
    } else {
      i += 1;
    }
  }

  return blocks;
}

export const MarkdownMessage: React.FC<Props> = ({ content, isStreaming }) => {
  const blocks = useMemo(() => parseMarkdownBlocks(content || ""), [content]);

  return (
    <div className="md-body">
      {blocks.map((blk, idx) => {
        if (blk.type === "code") {
          return <CodeFenceBlock key={idx} lang={blk.lang} code={blk.code} />;
        }
        if (blk.type === "hr") {
          return <hr key={idx} className="md-hr" />;
        }
        if (blk.type === "heading") {
          const Tag = (`h${Math.min(4, Math.max(1, blk.level))}`) as "h1" | "h2" | "h3" | "h4";
          return <Tag key={idx} className={`md-h md-h${blk.level}`}>{renderInline(blk.text)}</Tag>;
        }
        if (blk.type === "blockquote") {
          return (
            <blockquote key={idx} className="md-quote">
              {blk.lines.map((ln, j) => (
                <p key={j}>{renderInline(ln)}</p>
              ))}
            </blockquote>
          );
        }
        if (blk.type === "ul") {
          return (
            <ul key={idx} className="md-list">
              {blk.items.map((it, j) => (
                <li key={j}>{renderInline(it)}</li>
              ))}
            </ul>
          );
        }
        if (blk.type === "ol") {
          return (
            <ol key={idx} className="md-list is-ordered">
              {blk.items.map((it, j) => (
                <li key={j}>{renderInline(it)}</li>
              ))}
            </ol>
          );
        }
        if (blk.type === "table") {
          return (
            <div key={idx} className="md-table-wrap">
              <table className="md-table">
                <thead>
                  <tr>
                    {blk.headers.map((h, j) => (
                      <th key={j}>{renderInline(h)}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {blk.rows.map((row, rIdx) => (
                    <tr key={rIdx}>
                      {blk.headers.map((_, cIdx) => (
                        <td key={cIdx}>{renderInline(row[cIdx] || "")}</td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          );
        }
        return (
          <p key={idx} className="md-p">
            {blk.lines.map((ln, j) => (
              <React.Fragment key={j}>
                {renderInline(ln)}
                {j < blk.lines.length - 1 && <br />}
              </React.Fragment>
            ))}
          </p>
        );
      })}
      {isStreaming && <span className="md-stream-caret" aria-hidden="true" />}
    </div>
  );
};
