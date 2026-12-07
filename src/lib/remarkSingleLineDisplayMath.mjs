// remark-math v6 (micromark-extension-math v3) parses `$$x$$` written on one line as
// *text* math: an `inlineMath` node with class `math-inline`, so rehype-katex renders it
// inline (left-aligned, text-size, no `.katex-display`). Only the fenced form
// (`$$` / formula / `$$` on separate lines) becomes flow `math`.
//
// This plugin runs after remark-math and promotes every `$$…$$` that sits on a line of
// its own to flow math, splitting its paragraph around it when text shares the
// paragraph. `$…$`, and `$$…$$` with text on the same line, are left inline.

const LINE_END = /\n[ \t]*$/;
const LINE_START = /^[ \t]*\n/;

/** @param {any} node @param {string} src */
function isDoubleDollar(node, src) {
  const offset = node.position?.start?.offset;
  return node.type === 'inlineMath' && offset != null && src.startsWith('$$', offset);
}

/** @param {any[]} kids @param {number} i */
function isOnOwnLine(kids, i) {
  const prev = kids[i - 1];
  const next = kids[i + 1];
  const prevOk = !prev || prev.type === 'break' || (prev.type === 'text' && LINE_END.test(prev.value));
  const nextOk = !next || next.type === 'break' || (next.type === 'text' && LINE_START.test(next.value));
  return prevOk && nextOk;
}

/** @param {any} inline */
function toFlowMath(inline) {
  return {
    type: 'math',
    meta: null,
    value: inline.value,
    position: inline.position,
    // Same hast mapping mdast-util-math uses for fenced `$$` blocks.
    data: {
      hName: 'pre',
      hChildren: [
        {
          type: 'element',
          tagName: 'code',
          properties: { className: ['language-math', 'math-display'] },
          children: [{ type: 'text', value: inline.value }],
        },
      ],
    },
  };
}

/** Paragraph from `kids`, minus the line breaks that bordered a promoted equation. */
function paragraphFrom(kids, template) {
  const children = kids.map((k) => (k.type === 'text' ? { ...k } : k));
  const first = children[0];
  const last = children[children.length - 1];
  if (first?.type === 'text') first.value = first.value.replace(/^\s+/, '');
  if (last?.type === 'text') last.value = last.value.replace(/\s+$/, '');
  if (last?.type === 'break') children.pop();
  const kept = children.filter((k) => !(k.type === 'text' && k.value === ''));
  return kept.length ? { ...template, children: kept } : null;
}

/** @param {any} paragraph @param {string} src @returns {any[] | null} replacement nodes */
function splitParagraph(paragraph, src) {
  const kids = paragraph.children;
  const out = [];
  let buf = [];
  let promoted = false;
  const flush = () => {
    const p = buf.length ? paragraphFrom(buf, paragraph) : null;
    if (p) out.push(p);
    buf = [];
  };
  kids.forEach((kid, i) => {
    if (isDoubleDollar(kid, src) && isOnOwnLine(kids, i)) {
      flush();
      out.push(toFlowMath(kid));
      promoted = true;
    } else {
      buf.push(kid);
    }
  });
  if (!promoted) return null;
  flush();
  return out;
}

export default function remarkSingleLineDisplayMath() {
  return (/** @type {any} */ tree, /** @type {any} */ file) => {
    const src = String(file.value ?? '');
    /** @param {any} parent */
    const walk = (parent) => {
      if (!Array.isArray(parent.children)) return;
      for (let i = 0; i < parent.children.length; i++) {
        const node = parent.children[i];
        if (node.type === 'paragraph') {
          const replacement = splitParagraph(node, src);
          if (replacement) {
            parent.children.splice(i, 1, ...replacement);
            i += replacement.length - 1;
          }
        } else {
          walk(node);
        }
      }
    };
    walk(tree);
  };
}
