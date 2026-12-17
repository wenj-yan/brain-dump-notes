<script setup>
// Fixed ridgelines with fine, deterministic variations for server rendering.
function ridge(heights) {
  const points = []
  for (let x = 0; x < 720; x++) {
    const i = Math.floor(x / 60)
    const y = heights[i] + (heights[i + 1] - heights[i]) * (x % 60) / 60
      + 3 * Math.sin(x / 13) + 2 * Math.sin(x / 5) + Math.sin(x * 3)
    points.push(x + ',' + Math.round(y))
  }
  return 'M0 180L' + points.join(' ') + 'V180Z'
}
const layers = [
  [160,145,125,140,112,100,72,94,65,34,68,88,62],
  [180,169,150,124,143,128,99,77,109,87,57,85,73],
  [180,180,178,168,143,120,136,118,128,102,114,82,59],
  [180,180,180,180,180,178,165,148,154,143,121,111,94],
].map(ridge)
</script>

<template>
  <svg class="landscape" viewBox="0 0 720 180" aria-hidden="true">
    <defs>
      <linearGradient id="mist" x2="0" y2="1">
        <stop stop-color="currentColor" />
        <stop offset="1" stop-color="currentColor" stop-opacity=".1" />
      </linearGradient>
      <linearGradient id="fade">
        <stop stop-color="white" stop-opacity="0" />
        <stop offset=".48" stop-color="white" />
        <stop offset=".94" stop-color="white" />
        <stop offset="1" stop-color="white" stop-opacity="0" />
      </linearGradient>
      <mask id="edges"><rect width="720" height="180" fill="url(#fade)" /></mask>
    </defs>
    <g mask="url(#edges)">
      <circle cx="440" cy="58" r="23" fill="#df7956" opacity=".85" />
      <path v-for="(d,i) in layers" :key="i" :d="d" fill="url(#mist)" :opacity=".22 + i * .21" />
      <path fill="none" stroke="currentColor" stroke-width="1.6"
        d="M304 60q6 0 9 5q2-6 9-8 M333 48q5 1 7 4q3-5 8-5 M353 64q4 0 6 3q2-4 6-5" />
    </g>
  </svg>
</template>

<style scoped>
.landscape {
  position: absolute;
  z-index: -1;
  right: 0;
  bottom: 0;
  width: 68%;
  color: #24675e;
}
.dark .landscape { color: #8ccec1; }
@media (max-width: 600px) {
  .landscape { width: 62%; max-width: 255px; bottom: 54px; }
}
</style>
