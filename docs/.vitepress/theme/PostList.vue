<script setup>
import { computed, onMounted, onUnmounted, ref } from 'vue'
import { withBase } from 'vitepress'
import Landscape from './Landscape.vue'

const props = defineProps({ posts: { type: Array, required: true } })
const active = ref('')
const month = p => p.date.slice(0, 7)
const topic = p => p.section

function group(title, key, value, icon) {
  const counts = new Map()
  for (const post of props.posts) {
    const name = value(post)
    counts.set(name, (counts.get(name) || 0) + 1)
  }
  return {
    title, icon,
    items: Array.from(counts, ([name, count]) => ({
      id: key + '=' + encodeURIComponent(name),
      label: key === 'month' ? name.replace(/-0?/, '年') + '月' : name,
      count,
      matches: post => value(post) === name,
    })),
  }
}

const groups = computed(() => [
  group('课题分类', 'topic', topic, 'M2 6a2 2 0 0 1 2-2h5l2 3h9a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2Z'),
  group('时间归档', 'month', month, 'M5 5h14q2 0 2 2v12q0 2-2 2H5q-2 0-2-2V7q0-2 2-2M7 3v4m10-4v4M3 10h18'),
])
const selected = computed(() => groups.value.flatMap(g => g.items).find(i => i.id === active.value))
const visible = computed(() => selected.value ? props.posts.filter(selected.value.matches) : props.posts)

function syncFilter() {
  active.value = location.hash.slice(1)
}
onMounted(() => {
  syncFilter()
  window.addEventListener('hashchange', syncFilter)
})
onUnmounted(() => window.removeEventListener('hashchange', syncFilter))

function select(id) {
  history.pushState(history.state, '', '#' + id)
  syncFilter()
  window.scrollTo(0, 0)
}
</script>

<template>
  <header>
    <Landscape />
    <h1>学习笔记</h1>
    <p>记录模型架构、算子优化与工程实践</p>
  </header>

  <div class="columns">
    <aside>
      <section v-for="group in groups" :key="group.title">
        <h2>
          <svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linejoin="round" stroke-linecap="round" aria-hidden="true">
            <path :d="group.icon" />
          </svg>
          {{ group.title }}
        </h2>
        <button v-for="item in group.items" :key="item.id" :aria-pressed="item === selected"
          @click="select(item === selected ? '' : item.id)">
          {{ item.label }} <span>{{ item.count }}</span>
        </button>
      </section>
    </aside>

    <div class="feed">
      <div v-if="selected" class="filter">
        {{ selected.label }} · {{ visible.length }} 篇
        <button @click="select('')">全部文章 ×</button>
      </div>
      <article v-for="post in visible" :key="post.url">
        <div class="meta">
          <time :datetime="post.date">{{ post.date }}</time>
          <button @click="select('topic=' + encodeURIComponent(post.section))">{{ post.section }}</button>
        </div>
        <h2><a :href="withBase(post.url)">{{ post.title }}</a></h2>
        <p>{{ post.description }}</p>
        <a class="more" :href="withBase(post.url)" :aria-label="'阅读全文 ' + post.title">阅读全文 <span>→</span></a>
      </article>
    </div>
  </div>
</template>

<style>
.blog {
  --ink: #18695e;
  max-width: 1120px;
  margin: auto;
  padding: 0 36px 48px;
  font-family: "Segoe UI", "Microsoft YaHei", sans-serif;
}
.dark .blog { --ink: #80cfc1; }
</style>

<style scoped>
header {
  position: relative;
  isolation: isolate;
  padding: 52px 0 38px;
  border-bottom: 1px solid var(--vp-c-divider);
}
h1, h2 { font-family: Georgia, "Songti SC", SimSun, serif; font-weight: 700; }
h1 { font-size: 38px; letter-spacing: .08em; line-height: 1.4; }
header p { margin-top: 8px; font-size: 15px; color: var(--vp-c-text-2); }
.columns {
  display: grid;
  grid-template-columns: minmax(0, 1fr) 224px;
  gap: 8%;
  padding-top: 38px;
}
aside { grid-column: 2; grid-row: 1; }
.feed { grid-column: 1; grid-row: 1; }
section + section { margin-top: 36px; }
aside h2 {
  display: flex;
  align-items: center;
  gap: 9px;
  font-size: 18px;
  padding-bottom: 12px;
  border-bottom: 1px solid var(--vp-c-divider);
  margin-bottom: 9px;
}
svg, .more, .filter, .meta button, a:hover, button:hover, button[aria-pressed=true] { color: var(--ink); }
aside button, .filter {
  display: flex;
  align-items: center;
  justify-content: space-between;
  width: 100%;
  padding: 7px 0;
  font-size: 15px;
}
aside span, time { font: 14px/1.6 var(--vp-font-family-mono); color: var(--vp-c-text-2); }
button[aria-pressed=true] { font-weight: bold; text-decoration: underline; text-underline-offset: 5px; }
.filter { margin-bottom: 22px; }
article + article {
  border-top: 1px solid var(--vp-c-divider);
  margin-top: 30px;
  padding-top: 30px;
}
.meta { display: flex; align-items: center; font-size: 14px; }
time::after { content: "·"; margin: 0 12px; }
article h2 { font-size: 25px; line-height: 1.48; margin: 9px 0 12px; overflow-wrap: anywhere; }
article p { font-size: 16px; line-height: 1.9; opacity: .86; overflow-wrap: anywhere; }
.more { display: inline-block; margin-top: 13px; font-size: 14px; font-weight: 600; }
.more span { margin-left: 4px; font-size: 17px; }
.more:hover, button:hover { text-decoration: underline; text-underline-offset: 4px; }
@media (max-width: 780px) {
  .blog { padding: 0 20px 40px; }
  header { padding: 34px 0 23px; }
  h1 { font-size: 30px; }
  header p { font-size: 13px; }
  .columns { display: block; padding-top: 16px; }
  aside { padding-bottom: 16px; border-bottom: 1px solid var(--vp-c-divider); margin-bottom: 24px; }
  section { display: flex; flex-wrap: wrap; column-gap: 15px; align-items: center; }
  section + section { margin-top: 6px; }
  aside h2 { font-size: 15px; margin: 0; padding: 0; border: none; gap: 5px; }
  aside button { width: auto; font-size: 14px; padding: 5px 0; }
  aside span { display: none; }
  article h2 { font-size: 22px; }
}
</style>
