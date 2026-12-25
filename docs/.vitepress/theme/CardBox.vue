<script setup>
import { computed, onMounted, onUnmounted, ref } from 'vue'
import { withBase } from 'vitepress'
import Landscape from './Landscape.vue'

const props = defineProps({
  boxes: { type: Array, required: true },
  cards: { type: Array, required: true },
})

const activeBox = ref('')
const activeTag = ref('')
const keyword = ref('')
const expanded = ref({})

const boxMap = computed(() => {
  const map = new Map()
  for (const b of props.boxes) map.set(b.id, b)
  return map
})

const currentBox = computed(() => boxMap.value.get(activeBox.value) ?? null)

const boxCards = computed(() => {
  if (!activeBox.value) return props.cards
  return props.cards.filter(c => c.box === activeBox.value)
})

const availableTags = computed(() => {
  const counts = new Map()
  for (const c of boxCards.value) {
    for (const t of c.tags) {
      counts.set(t, (counts.get(t) ?? 0) + 1)
    }
  }
  return Array.from(counts.entries())
    .map(([name, count]) => ({ name, count }))
    .sort((a, b) => b.count - a.count || a.name.localeCompare(b.name, 'zh-CN'))
})

const visibleCards = computed(() => {
  const q = keyword.value.trim().toLowerCase()
  return boxCards.value.filter((c) => {
    if (activeTag.value && !c.tags.includes(activeTag.value)) return false
    if (!q) return true
    return (
      c.title.toLowerCase().includes(q) ||
      c.plainText.toLowerCase().includes(q) ||
      c.tags.some(t => t.toLowerCase().includes(q))
    )
  })
})

function isLongCard(card) {
  return card.plainText.length > 210 || (card.html.match(/<(pre|ul|ol|table|blockquote)\b/g)?.length ?? 0) >= 2
}

function toggleExpand(id) {
  expanded.value = { ...expanded.value, [id]: !expanded.value[id] }
}

function writeHash() {
  const params = new URLSearchParams()
  if (activeBox.value) params.set('box', activeBox.value)
  if (activeTag.value) params.set('tag', activeTag.value)
  const hash = params.toString() ? `#${params.toString()}` : ''
  history.replaceState(history.state, '', location.pathname + location.search + hash)
}

function syncFromHash() {
  const raw = location.hash.slice(1)
  const params = new URLSearchParams(raw)
  const box = params.get('box') ?? ''
  const tag = params.get('tag') ?? ''
  activeBox.value = boxMap.value.has(box) ? box : ''
  activeTag.value = tag
}

function selectBox(id) {
  activeBox.value = activeBox.value === id ? '' : id
  activeTag.value = ''
  writeHash()
}

function selectTag(tag) {
  activeTag.value = activeTag.value === tag ? '' : tag
  writeHash()
}

function clearFilters() {
  activeBox.value = ''
  activeTag.value = ''
  keyword.value = ''
  writeHash()
}

onMounted(() => {
  syncFromHash()
  window.addEventListener('hashchange', syncFromHash)
})

onUnmounted(() => {
  window.removeEventListener('hashchange', syncFromHash)
})
</script>

<template>
  <div class="cardbox-page">
    <header class="cb-header">
      <Landscape />
      <div class="cb-title-row">
        <div>
          <h1>知识卡片盒</h1>
          <p>
            {{ boxes.length }} 个分类盒子 · 共 {{ cards.length }} 张活页便签，收录随手可得的碎片洞见
          </p>
        </div>
        <label class="cb-search" aria-label="筛选知识卡片">
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
            <circle cx="11" cy="11" r="8" />
            <path d="m21 21-4.3-4.3" />
          </svg>
          <input
            v-model="keyword"
            type="search"
            placeholder="过滤卡片标题、正文或标签…"
          >
        </label>
      </div>
    </header>

    <!-- 卡片盒子架：一个盒子一个分类 -->
    <section class="shelf-section" aria-label="分类卡片盒子">
      <div class="section-bar">
        <h2>
          <span class="bar-dot" />
          分类卡片盒
        </h2>
        <button
          v-if="activeBox || activeTag || keyword"
          class="reset-btn"
          @click="clearFilters"
        >
          查看全部盒子 ({{ cards.length }})
        </button>
      </div>

      <div class="box-shelf">
        <button
          v-for="box in boxes"
          :key="box.id"
          type="button"
          class="index-box"
          :class="[`accent-${box.accent}`, { open: activeBox === box.id }]"
          :aria-pressed="activeBox === box.id"
          @click="selectBox(box.id)"
        >
          <!-- 盒子里的活页纸片顶边（3层叠放效果） -->
          <span class="paper-stack" aria-hidden="true">
            <span class="peek-sheet sheet-back" />
            <span class="peek-sheet sheet-mid" />
            <span class="peek-sheet sheet-front">
              <span class="mini-holes">
                <i /><i /><i /><i /><i />
              </span>
            </span>
          </span>

          <!-- 盒子正面抽屉面板 -->
          <span class="box-body">
            <span class="box-tab">{{ box.count }} 张</span>
            <span class="box-plate">
              <span class="plate-rivet left" aria-hidden="true" />
              <span class="plate-text">
                <strong>{{ box.name }}</strong>
                <small>{{ box.desc }}</small>
              </span>
              <span class="plate-rivet right" aria-hidden="true" />
            </span>
          </span>
        </button>
      </div>
    </section>

    <!-- 当前打开的盒子 & 标签筛选栏 -->
    <section class="cards-section" aria-label="活页便签卡片">
      <div class="drawer-bar">
        <div class="drawer-heading">
          <span
            class="drawer-badge"
            :class="currentBox ? `accent-${currentBox.accent}` : 'accent-all'"
          >
            {{ currentBox ? currentBox.name : '全部盒子' }}
          </span>
          <span class="drawer-count">
            显示 {{ visibleCards.length }} 张便签
          </span>
        </div>

        <div v-if="availableTags.length" class="tag-strip">
          <button
            v-for="t in availableTags"
            :key="t.name"
            type="button"
            class="tag-chip"
            :aria-pressed="activeTag === t.name"
            @click="selectTag(t.name)"
          >
            #{{ t.name }} <span>{{ t.count }}</span>
          </button>
        </div>
      </div>

      <!-- 活页便签纸网格 -->
      <div v-if="visibleCards.length" class="looseleaf-grid">
        <article
          v-for="(card, index) in visibleCards"
          :key="card.id"
          class="looseleaf-card"
          :class="[`accent-${boxMap.get(card.box)?.accent ?? 'teal'}`]"
        >
          <!-- 活页纸顶部打孔边 -->
          <div class="punch-bar" aria-hidden="true">
            <span v-for="n in 6" :key="n" class="punch-hole" />
          </div>

          <div class="card-inner">
            <header class="card-meta">
              <div class="meta-left">
                <span class="card-index">#{{ String(index + 1).padStart(2, '0') }}</span>
                <button
                  type="button"
                  class="box-pill"
                  @click="selectBox(card.box)"
                >
                  {{ boxMap.get(card.box)?.name ?? card.box }}
                </button>
              </div>
              <time :datetime="card.date">{{ card.date }}</time>
            </header>

            <h3 class="card-title">
              <a :href="withBase(card.url)">{{ card.title }}</a>
            </h3>

            <div class="title-rule" aria-hidden="true" />

            <div
              class="card-body vp-doc"
              :class="{ clamped: isLongCard(card) && !expanded[card.id] }"
              v-html="card.html"
            />

            <button
              v-if="isLongCard(card)"
              type="button"
              class="expand-btn"
              @click="toggleExpand(card.id)"
            >
              {{ expanded[card.id] ? '收起便签 ↑' : '展开完整便签 ↓' }}
            </button>

            <footer class="card-footer">
              <div class="card-tags">
                <button
                  v-for="tag in card.tags"
                  :key="tag"
                  type="button"
                  class="mini-tag"
                  :class="{ active: activeTag === tag }"
                  @click="selectTag(tag)"
                >
                  #{{ tag }}
                </button>
              </div>
              <a class="card-link" :href="withBase(card.url)">
                独立页 ↗
              </a>
            </footer>
          </div>
        </article>
      </div>

      <div v-else class="empty-box">
        <p>当前筛选条件下没有找到便签卡片。</p>
        <button type="button" class="reset-btn" @click="clearFilters">
          清空筛选条件
        </button>
      </div>
    </section>
  </div>
</template>

<style scoped>
.cardbox-page {
  --ink: #18695e;
  --paper-bg: #fffdf6;
  --paper-line: rgba(114, 143, 158, 0.16);
  --paper-margin: rgba(212, 108, 92, 0.24);
  --paper-border: #e5dfd1;
  --paper-shadow: rgba(54, 46, 33, 0.08);
  --hole-bg: #eef0ed;
  --hole-shadow: inset 0 1.5px 3px rgba(32, 28, 22, 0.28);
  --box-surface: #f4efe4;
  --box-border: #d9cfb9;
  --plate-bg: #fffdf8;

  max-width: 1120px;
  margin: 0 auto;
  padding: 0 36px 56px;
  font-family: "Segoe UI", "Microsoft YaHei", -apple-system, sans-serif;
}

:global(.dark) .cardbox-page {
  --ink: #80cfc1;
  --paper-bg: #1c2128;
  --paper-line: rgba(148, 175, 198, 0.09);
  --paper-margin: rgba(235, 134, 118, 0.22);
  --paper-border: #303843;
  --paper-shadow: rgba(0, 0, 0, 0.35);
  --hole-bg: #11151a;
  --hole-shadow: inset 0 1.5px 3px rgba(0, 0, 0, 0.72);
  --box-surface: #222730;
  --box-border: #363f4d;
  --plate-bg: #191e25;
}

/* 盒子与便签的主题色系 */
.accent-teal   { --accent: #18695e; --accent-soft: rgba(24, 105, 94, 0.12);  --accent-box: #e2efec; }
.accent-indigo { --accent: #4456a6; --accent-soft: rgba(68, 86, 166, 0.12);  --accent-box: #e6e9f6; }
.accent-amber  { --accent: #a6691e; --accent-soft: rgba(166, 105, 30, 0.13); --accent-box: #f5ebd8; }
.accent-coral  { --accent: #b8533f; --accent-soft: rgba(184, 83, 63, 0.12);  --accent-box: #f6e4df; }
.accent-sage   { --accent: #4d7850; --accent-soft: rgba(77, 120, 80, 0.12);  --accent-box: #e5efe5; }
.accent-all    { --accent: var(--ink); --accent-soft: rgba(24, 105, 94, 0.11); }

:global(.dark) .accent-teal   { --accent: #7ed1c2; --accent-soft: rgba(126, 209, 194, 0.14); --accent-box: #1c2c2b; }
:global(.dark) .accent-indigo { --accent: #9eb0ff; --accent-soft: rgba(158, 176, 255, 0.14); --accent-box: #202538; }
:global(.dark) .accent-amber  { --accent: #e5b268; --accent-soft: rgba(229, 178, 104, 0.14); --accent-box: #2e261b; }
:global(.dark) .accent-coral  { --accent: #e69583; --accent-soft: rgba(230, 149, 131, 0.14); --accent-box: #30211f; }
:global(.dark) .accent-sage   { --accent: #8ec994; --accent-soft: rgba(142, 201, 148, 0.14); --accent-box: #1e2b21; }

/* 页头 */
.cb-header {
  position: relative;
  isolation: isolate;
  padding: 52px 0 34px;
  border-bottom: 1px solid var(--vp-c-divider);
}

.cb-title-row {
  display: flex;
  align-items: flex-end;
  justify-content: space-between;
  gap: 24px;
  flex-wrap: wrap;
}

.cb-header h1 {
  font-family: Georgia, "Songti SC", SimSun, serif;
  font-size: 38px;
  font-weight: 700;
  letter-spacing: 0.08em;
  line-height: 1.35;
  margin: 0;
}

.cb-header p {
  margin: 8px 0 0;
  font-size: 15px;
  color: var(--vp-c-text-2);
}

.cb-search {
  display: flex;
  align-items: center;
  gap: 8px;
  min-width: 260px;
  padding: 8px 14px;
  border-radius: 999px;
  border: 1px solid var(--vp-c-divider);
  background: var(--vp-c-bg);
  color: var(--vp-c-text-2);
  transition: border-color 0.2s, box-shadow 0.2s;
}

.cb-search:focus-within {
  border-color: var(--ink);
  box-shadow: 0 0 0 3px rgba(24, 105, 94, 0.12);
}

.cb-search input {
  width: 100%;
  border: none;
  outline: none;
  background: transparent;
  font-size: 14px;
  color: var(--vp-c-text-1);
}

/* 卡片盒子架 */
.shelf-section {
  margin-top: 32px;
}

.section-bar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin-bottom: 18px;
}

.section-bar h2 {
  display: flex;
  align-items: center;
  gap: 8px;
  margin: 0;
  font-family: Georgia, "Songti SC", SimSun, serif;
  font-size: 19px;
  font-weight: 700;
}

.bar-dot {
  width: 8px;
  height: 8px;
  border-radius: 2px;
  background: var(--ink);
}

.reset-btn {
  padding: 5px 12px;
  border-radius: 6px;
  border: 1px solid var(--vp-c-divider);
  font-size: 13px;
  color: var(--ink);
  background: transparent;
  cursor: pointer;
  transition: background 0.2s, border-color 0.2s;
}

.reset-btn:hover {
  border-color: var(--ink);
  background: rgba(24, 105, 94, 0.08);
}

.box-shelf {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(215px, 1fr));
  gap: 20px;
}

/* 单个立体卡片盒 */
.index-box {
  position: relative;
  display: flex;
  flex-direction: column;
  padding: 20px 0 0;
  border: none;
  background: transparent;
  text-align: left;
  cursor: pointer;
  transition: transform 0.22s ease;
}

.index-box:hover {
  transform: translateY(-2px);
}

/* 盒子顶部探出的叠放活页纸边 */
.paper-stack {
  position: relative;
  height: 18px;
  margin: 0 12px;
  pointer-events: none;
}

.peek-sheet {
  position: absolute;
  left: 0;
  right: 0;
  bottom: -2px;
  height: 18px;
  border-radius: 5px 5px 0 0;
  border: 1px solid var(--paper-border);
  border-bottom: none;
  background: var(--paper-bg);
  transition: transform 0.25s ease;
}

.sheet-back {
  left: 10px;
  right: 10px;
  transform: translateY(-7px);
  opacity: 0.72;
}

.sheet-mid {
  left: 5px;
  right: 5px;
  transform: translateY(-3px);
  opacity: 0.88;
}

.sheet-front {
  display: flex;
  justify-content: center;
  align-items: center;
  transform: translateY(0);
}

.mini-holes {
  display: flex;
  gap: 14px;
  margin-bottom: 3px;
}

.mini-holes i {
  display: block;
  width: 5px;
  height: 5px;
  border-radius: 50%;
  background: var(--hole-bg);
  box-shadow: inset 0 1px 1.5px rgba(0, 0, 0, 0.28);
}

.index-box:hover .sheet-back,
.index-box.open .sheet-back {
  transform: translateY(-13px);
}

.index-box:hover .sheet-mid,
.index-box.open .sheet-mid {
  transform: translateY(-8px);
}

.index-box:hover .sheet-front,
.index-box.open .sheet-front {
  transform: translateY(-3px);
}

/* 盒身前面板 */
.box-body {
  position: relative;
  display: block;
  padding: 16px 14px 14px;
  border-radius: 4px 10px 10px 10px;
  border: 1.5px solid var(--box-border);
  border-top: 3px solid var(--accent);
  background: linear-gradient(180deg, var(--accent-box) 0%, var(--box-surface) 100%);
  box-shadow:
    0 5px 12px -4px var(--paper-shadow),
    inset 0 1px 0 rgba(255, 255, 255, 0.45);
  transition: border-color 0.2s, box-shadow 0.2s;
}

:global(.dark) .box-body {
  box-shadow:
    0 6px 14px -4px rgba(0, 0, 0, 0.45),
    inset 0 1px 0 rgba(255, 255, 255, 0.05);
}

.index-box.open .box-body {
  border-color: var(--accent);
  box-shadow:
    0 0 0 2px var(--accent-soft),
    0 10px 20px -8px var(--paper-shadow);
}

/* 盒子右上角标签页（显示张数） */
.box-tab {
  position: absolute;
  top: -13px;
  right: 12px;
  padding: 1px 9px;
  border-radius: 6px 6px 0 0;
  background: var(--accent);
  color: #fff;
  font: 600 11px/1.7 var(--vp-font-family-mono);
  letter-spacing: 0.02em;
}

:global(.dark) .box-tab {
  color: #11161b;
}

/* 正面复古索引名牌 */
.box-plate {
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 10px 10px;
  border-radius: 5px;
  border: 1px solid var(--box-border);
  background: var(--plate-bg);
  box-shadow: inset 0 0 0 2px transparent, 0 1px 2px rgba(0, 0, 0, 0.04);
}

.index-box.open .box-plate {
  border-color: var(--accent);
}

.plate-rivet {
  width: 6px;
  height: 6px;
  flex-shrink: 0;
  border-radius: 50%;
  background: var(--box-border);
  box-shadow: inset 0 1px 1px rgba(0, 0, 0, 0.25);
}

.plate-text {
  display: flex;
  flex-direction: column;
  min-width: 0;
  flex: 1;
}

.plate-text strong {
  font-family: Georgia, "Songti SC", SimSun, serif;
  font-size: 16px;
  color: var(--vp-c-text-1);
  line-height: 1.35;
}

.plate-text small {
  margin-top: 2px;
  font-size: 12px;
  color: var(--vp-c-text-2);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

/* 展开的抽屉栏与标签条 */
.cards-section {
  margin-top: 38px;
  padding-top: 26px;
  border-top: 1px dashed var(--vp-c-divider);
}

.drawer-bar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 14px;
  margin-bottom: 24px;
}

.drawer-heading {
  display: flex;
  align-items: center;
  gap: 12px;
}

.drawer-badge {
  padding: 4px 12px;
  border-radius: 999px;
  background: var(--accent-soft);
  color: var(--accent);
  font-size: 14px;
  font-weight: 600;
}

.drawer-count {
  font-size: 13px;
  color: var(--vp-c-text-2);
}

.tag-strip {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
}

.tag-chip {
  padding: 4px 10px;
  border-radius: 6px;
  border: 1px solid var(--vp-c-divider);
  background: var(--vp-c-bg);
  font-size: 12.5px;
  color: var(--vp-c-text-2);
  cursor: pointer;
  transition: all 0.18s;
}

.tag-chip span {
  margin-left: 3px;
  font-family: var(--vp-font-family-mono);
  opacity: 0.7;
}

.tag-chip:hover,
.tag-chip[aria-pressed='true'] {
  border-color: var(--ink);
  color: var(--ink);
  background: rgba(24, 105, 94, 0.08);
  font-weight: 600;
}

/* 活页便签纸网格 */
.looseleaf-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(380px, 1fr));
  gap: 26px;
  align-items: start;
}

.looseleaf-card {
  position: relative;
  border-radius: 6px 6px 8px 8px;
  border: 1px solid var(--paper-border);
  background-color: var(--paper-bg);
  /* 纸面横格暗纹 + 左侧装订细线 */
  background-image:
    linear-gradient(90deg, transparent 22px, var(--paper-margin) 22px, var(--paper-margin) 23px, transparent 23px),
    repeating-linear-gradient(
      to bottom,
      transparent 0,
      transparent 27px,
      var(--paper-line) 27px,
      var(--paper-line) 28px
    );
  background-position: 0 0, 0 58px;
  /* 底部两层叠纸投影感 */
  box-shadow:
    0 1px 2px var(--paper-shadow),
    0 6px 0 -3px var(--paper-bg),
    0 6px 0 -2px var(--paper-border),
    0 11px 22px -12px var(--paper-shadow);
  transition: transform 0.22s ease, box-shadow 0.22s ease;
}

.looseleaf-card:hover {
  transform: translateY(-3px);
  box-shadow:
    0 4px 10px var(--paper-shadow),
    0 6px 0 -3px var(--paper-bg),
    0 6px 0 -2px var(--paper-border),
    0 16px 28px -12px var(--paper-shadow);
}

/* 顶部活页装订打孔区 */
.punch-bar {
  display: flex;
  justify-content: space-evenly;
  align-items: center;
  padding: 10px 26px 8px;
  border-bottom: 1px dashed var(--paper-border);
  background: linear-gradient(180deg, rgba(0, 0, 0, 0.02) 0%, transparent 100%);
  border-radius: 6px 6px 0 0;
}

.punch-hole {
  position: relative;
  width: 11px;
  height: 11px;
  border-radius: 50%;
  background: var(--hole-bg);
  border: 1px solid var(--paper-border);
  box-shadow: var(--hole-shadow);
}

/* 卡片正文容器 */
.card-inner {
  padding: 14px 22px 16px 34px;
}

.card-meta {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  font-size: 12px;
  color: var(--vp-c-text-2);
}

.meta-left {
  display: flex;
  align-items: center;
  gap: 8px;
}

.card-index {
  font-family: var(--vp-font-family-mono);
  font-weight: 600;
  color: var(--accent);
}

.box-pill {
  padding: 1px 8px;
  border-radius: 4px;
  border: none;
  background: var(--accent-soft);
  color: var(--accent);
  font-size: 11.5px;
  font-weight: 600;
  cursor: pointer;
}

.box-pill:hover {
  text-decoration: underline;
}

.card-meta time {
  font-family: var(--vp-font-family-mono);
  font-size: 12px;
}

.card-title {
  margin: 10px 0 8px;
  font-family: Georgia, "Songti SC", SimSun, serif;
  font-size: 19px;
  font-weight: 700;
  line-height: 1.4;
}

.card-title a {
  color: var(--vp-c-text-1);
  text-decoration: none;
}

.card-title a:hover {
  color: var(--accent);
}

/* 经典索引卡片双横分割线 */
.title-rule {
  height: 4px;
  margin-bottom: 12px;
  border-top: 1.5px solid var(--accent);
  border-bottom: 1px solid var(--accent-soft);
  opacity: 0.72;
}

/* 渲染后的 Markdown 正文适配便签纸尺寸 */
.card-body {
  position: relative;
  font-family: "Segoe UI", "Microsoft YaHei", -apple-system, sans-serif;
  font-size: 14.5px;
  line-height: 1.85;
  color: var(--vp-c-text-1);
  overflow-wrap: anywhere;
}

.card-body.clamped {
  max-height: 230px;
  overflow: hidden;
  mask-image: linear-gradient(to bottom, #000 72%, transparent 100%);
  -webkit-mask-image: linear-gradient(to bottom, #000 72%, transparent 100%);
}

.card-body :deep(p) {
  margin: 0 0 10px;
  line-height: 1.85;
}

.card-body :deep(p:last-child) {
  margin-bottom: 0;
}

.card-body :deep(h2),
.card-body :deep(h3),
.card-body :deep(h4) {
  margin: 12px 0 6px;
  padding: 0;
  border: none;
  font-size: 15px;
  font-weight: 700;
}

.card-body :deep(ul),
.card-body :deep(ol) {
  margin: 6px 0 10px;
  padding-left: 1.25em;
}

.card-body :deep(li) {
  margin: 2px 0;
}

.card-body :deep(div[class*='language-']) {
  margin: 10px 0;
  border-radius: 6px;
  font-size: 12.5px;
}

.card-body :deep(blockquote) {
  margin: 8px 0;
  padding: 4px 12px;
  border-left: 3px solid var(--accent);
  background: var(--accent-soft);
  border-radius: 0 4px 4px 0;
  color: var(--vp-c-text-2);
}

.card-body :deep(table) {
  display: block;
  overflow-x: auto;
  margin: 10px 0;
  font-size: 13px;
}

.card-body :deep(mjx-container) {
  overflow-x: auto;
  max-width: 100%;
}

.expand-btn {
  display: inline-block;
  margin-top: 8px;
  padding: 2px 0;
  border: none;
  background: transparent;
  color: var(--accent);
  font-size: 13px;
  font-weight: 600;
  cursor: pointer;
}

.expand-btn:hover {
  text-decoration: underline;
  text-underline-offset: 3px;
}

.card-footer {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  margin-top: 14px;
  padding-top: 10px;
  border-top: 1px dashed var(--paper-border);
}

.card-tags {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
}

.mini-tag {
  padding: 1px 7px;
  border-radius: 4px;
  border: 1px solid var(--paper-border);
  background: rgba(128, 128, 128, 0.05);
  color: var(--vp-c-text-2);
  font-size: 11.5px;
  cursor: pointer;
  transition: all 0.16s;
}

.mini-tag:hover,
.mini-tag.active {
  border-color: var(--accent);
  color: var(--accent);
  background: var(--accent-soft);
}

.card-link {
  flex-shrink: 0;
  font-size: 12.5px;
  font-weight: 600;
  color: var(--accent);
  text-decoration: none;
}

.card-link:hover {
  text-decoration: underline;
  text-underline-offset: 3px;
}

.empty-box {
  padding: 48px 20px;
  text-align: center;
  border: 1px dashed var(--vp-c-divider);
  border-radius: 10px;
  color: var(--vp-c-text-2);
}

.empty-box p {
  margin: 0 0 14px;
}

@media (max-width: 780px) {
  .cardbox-page {
    padding: 0 18px 44px;
  }
  .cb-header {
    padding: 34px 0 24px;
  }
  .cb-header h1 {
    font-size: 30px;
  }
  .cb-search {
    width: 100%;
    min-width: 0;
  }
  .box-shelf {
    grid-template-columns: repeat(auto-fill, minmax(165px, 1fr));
    gap: 14px;
  }
  .looseleaf-grid {
    grid-template-columns: 1fr;
    gap: 20px;
  }
  .card-inner {
    padding: 12px 16px 14px 28px;
  }
}
</style>
