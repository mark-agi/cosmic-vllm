import React, { useEffect, useMemo, useRef, useState } from "react";

export interface AppleDropdownOption {
  value: string;
  label: string;
  subtitle?: string;
  group?: string;
  disabled?: boolean;
}

interface ApplePillDropdownProps {
  value: string;
  options: AppleDropdownOption[];
  onChange: (value: string) => void;
  prefix?: string;
  placeholder?: string;
  ariaLabel?: string;
  minMenuWidth?: number;
  maxMenuHeight?: number;
  align?: "left" | "right";
  fullWidth?: boolean;
  disabled?: boolean;
  compact?: boolean;
}

/**
 * 「神」 (shen) Custom Frosted Liquid Glass Dropdown.
 * Replaces every native OS <select> with a smooth, zero-clipping frosted glass menu
 * that harmonizes across both Claude Warm Alabaster Light & Warm Obsidian Dark modes.
 */
export const ApplePillDropdown: React.FC<ApplePillDropdownProps> = ({
  value,
  options,
  onChange,
  prefix,
  placeholder = "请选择…",
  ariaLabel,
  minMenuWidth = 200,
  maxMenuHeight = 320,
  align = "left",
  fullWidth = false,
  disabled = false,
  compact = false,
}) => {
  const [open, setOpen] = useState(false);
  const [openUp, setOpenUp] = useState(false);
  const wrapRef = useRef<HTMLDivElement | null>(null);
  const activeOpt = options.find((o) => o.value === value) || options[0];

  const grouped = useMemo(() => {
    const hasGroups = options.some((o) => Boolean(o.group));
    if (!hasGroups) return [{ group: "", items: options }];
    const map = new Map<string, AppleDropdownOption[]>();
    for (const opt of options) {
      const g = opt.group || "其他";
      const list = map.get(g) || [];
      list.push(opt);
      map.set(g, list);
    }
    return Array.from(map.entries()).map(([group, items]) => ({ group, items }));
  }, [options]);

  useEffect(() => {
    if (!open) return;
    const onDocClick = (e: MouseEvent) => {
      if (wrapRef.current && !wrapRef.current.contains(e.target as Node)) {
        setOpen(false);
      }
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setOpen(false);
    };
    document.addEventListener("mousedown", onDocClick);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("mousedown", onDocClick);
      document.removeEventListener("keydown", onKey);
    };
  }, [open]);

  return (
    <div
      ref={wrapRef}
      className={`apple-dd-wrap ${fullWidth ? "is-full" : ""}`}
    >
      <button
        type="button"
        disabled={disabled}
        className={`apple-dd-trigger ${open ? "is-open" : ""} ${fullWidth ? "is-full" : ""} ${compact ? "is-compact" : ""}`}
        aria-haspopup="listbox"
        aria-expanded={open}
        aria-label={ariaLabel || activeOpt?.label || placeholder}
        onClick={() => {
          if (disabled) return;
          if (!open && wrapRef.current) {
            const rect = wrapRef.current.getBoundingClientRect();
            const spaceBelow = window.innerHeight - rect.bottom;
            setOpenUp(spaceBelow < Math.min(maxMenuHeight, 240) && rect.top > spaceBelow);
          }
          setOpen((v) => !v);
        }}
      >
        {prefix && <span className="apple-dd-prefix">{prefix}</span>}
        <span className="apple-dd-val">{activeOpt?.label || placeholder}</span>
        <svg
          className={`apple-dd-chevron ${open ? "is-open" : ""}`}
          width="11"
          height="11"
          viewBox="0 0 12 12"
          fill="none"
          aria-hidden="true"
        >
          <path
            d="M2.5 4.5L6 8L9.5 4.5"
            stroke="currentColor"
            strokeWidth="1.6"
            strokeLinecap="round"
            strokeLinejoin="round"
          />
        </svg>
      </button>

      {open && (
        <div
          className="apple-dd-menu scroll-area"
          role="listbox"
          style={{
            minWidth: fullWidth ? "100%" : minMenuWidth,
            maxHeight: maxMenuHeight,
            right: align === "right" ? 0 : undefined,
            left: align === "left" ? 0 : undefined,
            top: openUp ? "auto" : "calc(100% + 7px)",
            bottom: openUp ? "calc(100% + 7px)" : "auto",
          }}
        >
          {options.length === 0 ? (
            <div style={{ padding: "10px 12px", fontSize: 12, color: "var(--ink-muted)", textAlign: "center" }}>
              暂无可选项
            </div>
          ) : grouped.map((section) => (
            <React.Fragment key={section.group || "_default"}>
              {section.group && (
                <div className="apple-dd-group">{section.group}</div>
              )}
              {section.items.map((opt) => {
                const selected = opt.value === value;
                return (
                  <button
                    key={opt.value}
                    type="button"
                    role="option"
                    aria-selected={selected}
                    disabled={opt.disabled}
                    className={`apple-dd-item ${selected ? "is-selected" : ""}`}
                    onClick={() => {
                      if (opt.disabled) return;
                      onChange(opt.value);
                      setOpen(false);
                    }}
                  >
                    <span className="apple-dd-item-copy">
                      <strong>{opt.label}</strong>
                      {opt.subtitle && <small>{opt.subtitle}</small>}
                    </span>
                    {selected && (
                      <svg
                        width="13"
                        height="13"
                        viewBox="0 0 16 16"
                        fill="none"
                        aria-hidden="true"
                        style={{ flexShrink: 0, color: "var(--accent)" }}
                      >
                        <path
                          d="M3.2 8.4L6.6 11.8L13 4.6"
                          stroke="currentColor"
                          strokeWidth="1.9"
                          strokeLinecap="round"
                          strokeLinejoin="round"
                        />
                      </svg>
                    )}
                  </button>
                );
              })}
            </React.Fragment>
          ))}
        </div>
      )}
    </div>
  );
};
