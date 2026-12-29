class StaleCollection extends Error {}

// Keep a scrollable collection's measured heights separate from its mounted cards.
class WindowedList {
  constructor({ count, estimate, read, render, reload, pageSize = 24 }) {
    this.count = count;
    this.estimate = estimate;
    this.read = read;
    this.render = render;
    this.reload = reload;
    this.pageSize = pageSize;
    this.pages = new Map();
    this.pending = new Map();
    this.failed = new Map();
    this.mounted = new Map();
    this.measured = new Map();
    this.heightDeltas = new Float64Array(count + 1);
    this.controller = new AbortController();
    this.node = document.createElement("div");
    this.node.className = "windowed-list";
    this.node.setAttribute("role", "list");
    this.top = document.createElement("div");
    this.bottom = document.createElement("div");
    this.top.setAttribute("aria-hidden", "true");
    this.bottom.setAttribute("aria-hidden", "true");
    this.node.append(this.top, this.bottom);
    this.setSpacers(0, 0);
    this.resize = new ResizeObserver((entries) => this.measure(entries));
  }

  connect(panel) {
    this.panel = panel;
    this.onScroll = () => this.schedule();
    panel.addEventListener("scroll", this.onScroll, { passive: true });
    window.addEventListener("scroll", this.onScroll, { passive: true });
    this.resize.observe(panel);
    this.update();
  }

  disconnect() {
    this.controller.abort();
    if (this.panel) this.panel.removeEventListener("scroll", this.onScroll);
    window.removeEventListener("scroll", this.onScroll);
    this.resize.disconnect();
    cancelAnimationFrame(this.frame);
    this.panel = null;
  }

  scrollAnchor() {
    if (!this.panel || !this.count) return null;
    const top = this.panel.getBoundingClientRect().top - this.node.getBoundingClientRect().top;
    if (top <= 0) return null;
    const index = Math.min(this.count - 1, this.indexAt(top));
    return { index, within: top - this.heightBefore(index) };
  }

  restoreAnchor(anchor) {
    if (!anchor || !this.panel || !this.count) return;
    const index = Math.min(this.count - 1, anchor.index);
    const top = this.node.getBoundingClientRect().top - this.panel.getBoundingClientRect().top;
    this.panel.scrollTop += top + this.heightBefore(index) + anchor.within;
    this.schedule();
  }

  schedule() {
    if (this.frame || !this.panel) return;
    this.frame = requestAnimationFrame(() => {
      this.frame = 0;
      this.update();
    });
  }

  heightBefore(end) {
    let height = end * this.estimate;
    for (let index = end; index > 0; index -= index & -index) {
      height += this.heightDeltas[index];
    }
    return height;
  }

  indexAt(height) {
    let first = 0;
    let end = this.count;
    while (first < end) {
      const middle = Math.floor((first + end) / 2);
      if (this.heightBefore(middle + 1) <= height) first = middle + 1;
      else end = middle;
    }
    return first;
  }

  measure(entries) {
    if (!this.panel) return;
    const listTop = this.node.getBoundingClientRect().top;
    let adjustment = 0;
    for (const { target, borderBoxSize } of entries) {
      if (target === this.panel) continue;
      const index = Number(target.dataset.itemIndex);
      if (this.mounted.get(index) !== target || !target.hasItem) continue;
      const height = borderBoxSize[0].blockSize;
      const previous = this.measured.get(index) ?? this.estimate;
      if (Math.abs(height - previous) < 0.5) continue;
      if (listTop + this.heightBefore(index + 1) < this.panel.getBoundingClientRect().top) {
        adjustment += height - previous;
      }
      this.measured.set(index, height);
      for (let key = index + 1; key <= this.count; key += key & -key) {
        this.heightDeltas[key] += height - previous;
      }
    }
    if (this.start !== undefined) this.setSpacers(this.start, this.end);
    if (adjustment) this.panel.scrollTop += adjustment;
    this.schedule();
  }

  setSpacers(start, end) {
    this.top.style.height = `${this.heightBefore(start)}px`;
    this.bottom.style.height = `${this.heightBefore(this.count) - this.heightBefore(end)}px`;
  }

  seed(offset, items) {
    this.pages.set(offset, items);
  }

  updateItems(update) {
    for (const [offset, items] of this.pages) this.pages.set(offset, items.map(update));
    this.schedule();
  }

  load(offset) {
    if (this.pending.has(offset) || this.pages.has(offset) || this.failed.has(offset)) return;
    const operation = Promise.resolve().then(() => this.read(offset, this.controller.signal));
    this.pending.set(offset, operation);
    operation.then((items) => {
      if (this.controller.signal.aborted) return;
      this.pages.delete(offset);
      this.seed(offset, items);
      if (this.pages.size > 8) {
        const farthest = [...this.pages.keys()].sort(
          (a, b) => Math.abs(b - this.start) - Math.abs(a - this.start)
        )[0];
        this.pages.delete(farthest);
      }
    }, (error) => {
      if (!this.controller.signal.aborted) this.failed.set(offset, error);
    }).finally(() => {
      this.pending.delete(offset);
      this.schedule();
    });
  }

  update() {
    if (!this.panel || !this.count) return;
    const panelRect = this.panel.getBoundingClientRect();
    const listTop = this.node.getBoundingClientRect().top;
    const viewportHeight = Math.min(this.panel.clientHeight, window.innerHeight);
    const visibleTop = Math.max(0, Math.max(0, panelRect.top) - listTop);
    const start = Math.max(0, this.indexAt(visibleTop) - 4);
    const end = Math.min(this.count, start + 32, this.indexAt(visibleTop + viewportHeight) + 5);
    this.start = start;
    this.end = end;
    this.setSpacers(start, end);
    for (const [index, wrapper] of this.mounted) {
      if (index < start || index >= end) {
        this.resize.unobserve(wrapper);
        wrapper.remove();
        this.mounted.delete(index);
      }
    }
    let next = this.bottom;
    for (let index = end - 1; index >= start; index--) {
      const offset = index - (index % this.pageSize);
      const item = this.pages.get(offset)?.[index - offset];
      let wrapper = this.mounted.get(index);
      if (!wrapper) {
        wrapper = document.createElement("div");
        wrapper.className = "windowed-row";
        wrapper.dataset.itemIndex = index;
        wrapper.setAttribute("role", "listitem");
        wrapper.setAttribute("aria-posinset", index + 1);
        wrapper.setAttribute("aria-setsize", this.count);
        this.mounted.set(index, wrapper);
        this.resize.observe(wrapper);
      }
      if (wrapper.nextSibling !== next) this.node.insertBefore(wrapper, next);
      next = wrapper;
      if (item !== undefined) {
        if (wrapper.item !== item) {
          wrapper.style.minHeight = "";
          wrapper.replaceChildren(this.render(item, index));
          wrapper.item = item;
          wrapper.hasItem = true;
        }
      } else if (!wrapper.hasItem) {
        const error = this.failed.get(offset);
        if (wrapper.loadingError !== error || !wrapper.firstChild) {
          wrapper.style.minHeight = `${this.estimate}px`;
          const status = document.createElement(error ? "button" : "span");
          status.className = "windowed-status";
          status.textContent = error ? `Retry — ${error.message}` : "Loading items…";
          if (error) status.addEventListener("click", () => {
            if (error instanceof StaleCollection && this.reload) this.reload();
            else {
              this.failed.delete(offset);
              this.schedule();
            }
          });
          wrapper.loadingError = error;
          wrapper.replaceChildren(status);
        }
        this.load(offset);
      }
    }
  }
}
