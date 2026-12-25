---
title: 知识卡片盒
layout: page
sidebar: false
---

<script setup>
import { data } from './cards.data'
import VisitStats from '../.vitepress/theme/VisitStats.vue'
</script>

<main>
  <CardBox :boxes="data.boxes" :cards="data.cards" />
  <VisitStats />
</main>
