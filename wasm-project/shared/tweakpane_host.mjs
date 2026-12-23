import {Pane} from 'tweakpane';

const decoder = new TextDecoder();
const readText = (memory, ptr, length) =>
  decoder.decode(new Uint8Array(memory.buffer, Number(ptr), Number(length)));

// Jacket transports f64 arguments in the raw bits of a BigInt slot.
const bits = new DataView(new ArrayBuffer(8));
function double(slot) {
  bits.setBigUint64(0, slot, true);
  return bits.getFloat64(0, true);
}

function mount(p, title, canvas) {
  const container = document.createElement('aside');
  container.className = 'mui-panel';
  container.setAttribute('aria-label', title);
  document.body.append(container);
  p.title = title;
  p.container = container;
  p.pane = new Pane({container, title});
  const close = document.createElement('button');
  close.className = 'mui-close';
  close.textContent = '×';
  close.setAttribute('aria-label', 'Close ' + title);
  close.onclick = () => {
    container.hidden = true;
    canvas.focus();
  };
  container.append(close);
}

// A label is unique within its kind and folder. Duplicate labels are
// disambiguated by occurrence in the declaration order.
function control(p, kind, label, create) {
  const base = JSON.stringify([p.group, kind, label]);
  const index = p.occurrences.get(base) ?? 0;
  p.occurrences.set(base, index + 1);
  const key = base + index;
  let item = p.controls.get(key);
  if (!item) {
    item = create(key);
    item.key = key;
    p.controls.set(key, item);
  }
  item.frame = p.frame;
  return item;
}

function binding(p, kind, name, value, options) {
  const item = control(p, kind, name, key => {
    const model = {value};
    const api = p.parent.addBinding(model, 'value', {label: name, ...options});
    api.element.classList.add('mui-' + kind);
    api.on('change', event => {
      if (p.refreshing || (kind === 'number' && !Number.isFinite(event.value))) return;
      p.queue.push({key, value: event.value});
    });
    return {model, api};
  });
  const next = p.event?.key === item.key ? p.event.value : value;
  if (item.model.value !== next) {
    p.refreshing = true;
    try {
      item.model.value = next;
      item.api.refresh();
    } finally {
      p.refreshing = false;
    }
  }
  return next;
}

export function createTweakpaneHost(canvas) {
  const panels = new Map();
  let serial = 0;
  function release([id]) {
    const p = panels.get(id);
    p?.pane?.dispose();
    p?.container?.remove();
    panels.delete(id);
  }

  // Only this call can access a Jai pointer. Cache copied names and JS
  // models, never the typed arrays or the current WebAssembly memory buffer.
  function named(fn) {
    return ([id, ptr, length, ...args], memory) =>
      fn(panels.get(id), readText(memory, ptr, length), args, memory);
  }

  const functions = {
    mui_create() {
      const id = BigInt(++serial);
      panels.set(id, {controls: new Map(), occurrences: new Map(), queue: [], frame: 0});
      return id;
    },
    mui_release: release,
    mui_reopen([id]) {
      const p = panels.get(id);
      if (p.container) {
        p.container.hidden = false;
        p.pane.expanded = true;
      }
    },
    mui_begin: named((p, title) => {
      if (!p.pane) mount(p, title, canvas);
      // Drain one event per evaluation in arrival order, even when the
      // controls are declared in a different order.
      if (p.container.hidden && !p.queue.length) return false;
      p.event = p.queue.shift();
      p.frame++;
      p.occurrences.clear();
      p.parent = p.pane;
      p.group = '';
      p.columns = 1;
      return true;
    }),
    mui_pending: ([id]) => panels.get(id).queue.length > 0,
    mui_end([id]) {
      const p = panels.get(id);
      for (const [key, item] of p.controls) {
        if (item.frame === p.frame) continue;
        item.api.dispose();
        p.controls.delete(key);
      }
      p.event = undefined;
    },
    mui_row([id, columns]) {
      panels.get(id).columns = Number(columns);
    },
    mui_label: named((p, title) => {
      control(p, 'label', title, () => {
        const api = p.parent.addBlade({view: 'text', value: title, parse: String, disabled: true});
        api.element.classList.add('mui-label');
        return {api};
      });
    }),
    mui_button: named((p, title) => {
      const item = control(p, 'button', title, key => {
        const api = p.parent.addButton({title});
        api.element.style.display = 'inline-block';
        api.element.style.boxSizing = 'border-box';
        api.element.style.width = (100 / p.columns) + '%';
        api.on('click', () => {
          p.queue.push({key});
          canvas.focus();
        });
        return {api};
      });
      return item.key === p.event?.key;
    }),
    mui_header: named((p, title) => {
      p.group = '';
      // The pane title itself is already a collapsible header.
      if (title === p.title) {
        p.parent = p.pane;
        return p.pane.expanded || !!p.event;
      }
      const folder = control(p, 'header', title, () => ({api: p.pane.addFolder({title})}));
      p.parent = folder.api;
      p.group = folder.key;
      return folder.api.expanded || !!p.event;
    }),
    mui_color: named((p, title, [ptr, channels], memory) => {
      const bytes = new Uint8Array(memory.buffer, Number(ptr), Number(channels));
      // Tweakpane infers the picker and alpha support from #rrggbb[aa].
      // Copy the value now so queued edits never reference live WASM memory.
      let color = '#';
      for (const byte of bytes) color += byte.toString(16).padStart(2, '0');
      const kind = bytes.length === 3 ? 'rgb' : 'rgba';
      const next = binding(p, kind, title, color, {picker: 'inline'});
      if (next === color) return false;
      for (let i = 0; i < bytes.length; i++) {
        bytes[i] = parseInt(next.slice(1 + 2 * i, 3 + 2 * i), 16);
      }
      return true;
    }),
    mui_slider: named((p, title, [ptr, low, high, step, digits], memory) => {
      const view = new DataView(memory.buffer, Number(ptr), 8);
      const value = view.getFloat64(0, true);
      const next = binding(p, 'number', title, value, {min: double(low), max: double(high),
        step: double(step), format: v => v.toFixed(Number(digits))});
      if (next === value) return false;
      view.setFloat64(0, next, true);
      return true;
    }),
  };
  return {functions, dispose() { for (const id of panels.keys()) release([id]); }};
}
