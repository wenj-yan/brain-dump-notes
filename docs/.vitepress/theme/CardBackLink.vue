<script setup>
import { computed } from 'vue'
import { useData, useRoute, withBase } from 'vitepress'

const route = useRoute()
const { frontmatter, page } = useData()

const cardBoxId = computed(() => {
  const match = route.path.match(/(?:^|\/)cards\/([^/]+)\/.+/)
  return match ? decodeURIComponent(match[1]) : ''
})

const cardTitle = computed(() => frontmatter.value?.title || page.value?.title || '')

const cardDate = computed(() => {
  const raw = frontmatter.value?.date
  if (!raw) return ''
  const d = raw instanceof Date ? raw : new Date(String(raw))
  return Number.isNaN(d.getTime()) ? String(raw) : d.toISOString().slice(0, 10)
})

const tags = computed(() => {
  const t = frontmatter.value?.tags
  if (Array.isArray(t)) return t.map(String)
  if (typeof t === 'string') return t.split(/[,，]/).map(s => s.trim()).filter(Boolean)
  return []
})
</script>

<template>
  <div v-if="cardBoxId" class="card-detail-head">
    <div class="card-detail-bar">
      <a class="back-link" :href="withBase(`/cards/#box=${encodeURIComponent(cardBoxId)}`)">
        ← 返回卡片盒
      </a>
      <div class="detail-meta">
        <time v-if="cardDate" :datetime="cardDate">{{ cardDate }}</time>
        <div v-if="tags.length" class="detail-tags">
          <a
            v-for="tag in tags"
            :key="tag"
            class="detail-tag"
            :href="withBase(`/cards/#box=${encodeURIComponent(cardBoxId)}&tag=${encodeURIComponent(tag)}`)"
          >
            #{{ tag }}
          </a>
        </div>
      </div>
    </div>

    <div class="detail-punch" aria-hidden="true">
      <span v-for="n in 8" :key="n" />
    </div>

    <h1 v-if="cardTitle" class="detail-title">{{ cardTitle }}</h1>
    <div class="detail-rule" aria-hidden="true" />
  </div>
</template>

<style scoped>
.card-detail-head {
  margin-bottom: 22px;
  font-family: "Segoe UI", "Microsoft YaHei", sans-serif;
}

/* 若卡片正文本身也写了重复的一级标题，避免双标题 */
.card-detail-head + :deep(.vp-doc > div > h1:first-child) {
  display: none;
}

.card-detail-bar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  margin-bottom: 18px;
  padding-bottom: 12px;
  border-bottom: 1px dashed var(--vp-c-divider);
}

.back-link {
  font-size: 14px;
  font-weight: 600;
  color: #18695e;
  text-decoration: none;
}

:global(.dark) .back-link {
  color: #80cfc1;
}

.back-link:hover {
  text-decoration: underline;
  text-underline-offset: 4px;
}

.detail-meta {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 10px;
}

.detail-meta time {
  font-family: var(--vp-font-family-mono);
  font-size: 12.5px;
  color: var(--vp-c-text-2);
}

.detail-tags {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
}

.detail-tag {
  padding: 2px 8px;
  border-radius: 4px;
  border: 1px solid var(--vp-c-divider);
  font-size: 12px;
  color: var(--vp-c-text-2);
  text-decoration: none;
}

.detail-tag:hover {
  border-color: #18695e;
  color: #18695e;
}

:global(.dark) .detail-tag:hover {
  border-color: #80cfc1;
  color: #80cfc1;
}

.detail-punch {
  display: flex;
  justify-content: space-between;
  max-width: 340px;
  margin-bottom: 14px;
}

.detail-punch span {
  width: 11px;
  height: 11px;
  border-radius: 50%;
  background: var(--vp-c-bg-soft);
  border: 1px solid var(--vp-c-divider);
  box-shadow: inset 0 1.5px 3px rgba(0, 0, 0, 0.22);
}

.detail-title {
  margin: 0 0 10px;
  font-family: Georgia, "Songti SC", SimSun, serif;
  font-size: 28px;
  font-weight: 700;
  line-height: 1.35;
  color: var(--vp-c-text-1);
}

.detail-rule {
  height: 4px;
  border-top: 1.5px solid #18695e;
  border-bottom: 1px solid rgba(24, 105, 94, 0.25);
}

:global(.dark) .detail-rule {
  border-top-color: #80cfc1;
  border-bottom-color: rgba(128, 207, 193, 0.25);
}
</style>
