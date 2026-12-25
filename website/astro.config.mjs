import { defineConfig } from 'astro/config';
import starlight from '@astrojs/starlight';

export default defineConfig({
  site: 'https://frankorz.com',
  base: '/afterpose',
  compressHTML: true,
  integrations: [starlight({
    title: 'afterpose',
    logo: { src: './src/assets/afterpose-mark.svg' },
    favicon: '/afterpose-mark.svg',
    editLink: { baseUrl: 'https://github.com/Latias94/afterpose/edit/main/website/' },
    expressiveCode: { themes: ['github-dark-default', 'github-light-default'] },
    customCss: ['./src/styles/custom.css'],
    components: {
      Hero: './src/components/Hero.astro',
      SocialIcons: './src/components/SocialIcons.astro',
      Footer: './src/components/Footer.astro',
      ThemeProvider: './src/components/ThemeProvider.astro',
    },
    sidebar: [
      { label: 'Getting started', items: ['getting-started/installation', 'getting-started/quickstart', 'getting-started/feature-flags'] },
      { label: 'Tutorials', items: [
        'tutorials', 'tutorials/seven-stage-pipeline',
        { label: 'Host engine integration', slug: 'tutorials/host-engine-integration' },
        'tutorials/rollback-netcode', 'tutorials/moving-platforms-foot-ik',
        'tutorials/spring-bone-hair', 'tutorials/motion-matching-controller',
      ] },
      { label: 'Concepts', items: ['concepts', 'concepts/skeleton-and-dirty-fk', 'concepts/determinism-and-ftz', 'concepts/coordinates-and-limits', 'concepts/zero-alloc-architecture'] },
      { label: 'Solvers & recipes', items: [
        'solvers', 'solvers/retargeting', 'solvers/inertialization',
        'solvers/two-bone-and-aim-ik', 'solvers/fabrik-ccd-and-coupling',
        'solvers/look-at-and-constraints', 'solvers/spring-bone-and-xpbd',
        'solvers/warping', 'solvers/foot-planting', 'solvers/hit-reaction-and-ragdoll',
        'solvers/motion-matching', 'solvers/rapier3d-and-custom-physics',
      ] },
      { label: 'Benchmarks & comparisons', items: ['benchmarks/benchmarks', 'benchmarks/cpp-shootout', 'benchmarks/non-goals'] },
      { label: 'Reference', items: ['reference/sandbox', 'reference/crates-and-msrv', 'reference/contributing'] },
    ],
  })],
});
