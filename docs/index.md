---
title: 学习笔记
layout: page
sidebar: false
---

<script setup>
import { data } from './recent.data'
import VisitStats from './.vitepress/theme/VisitStats.vue'
</script>

<main class="blog">
  <PostList :posts="data" />
  <VisitStats />
</main>
