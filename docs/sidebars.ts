import type {SidebarsConfig} from '@docusaurus/plugin-content-docs';

const sidebars: SidebarsConfig = {
  tutorialSidebar: [
    'overview',
    'quickstart',
    {
      type: 'category',
      label: 'Frontend',
      items: [
        'frontend/introduction',
        'frontend/api-reference',
        {
          type: 'category',
          label: 'TypeScript API',
          items: [
            'frontend/functions/App',
            'frontend/type-aliases/LayerMetadata',
          ],
        },
      ],
    },
    {
      type: 'category',
      label: 'Backend',
      items: [
        'backend/introduction',
        'backend/api',
      ],
    },
    {
      type: 'category',
      label: 'Database',
      items: [
        'database/schema',
        'database/postgis-reference',
        'database/migrations',
      ],
    },
    {
      type: 'category',
      label: 'Infrastructure',
      items: [
        'infrastructure/architecture',
        'infrastructure/nginx-config',
        {
          type: 'category',
          label: 'Playbooks',
          items: [
            'infrastructure/playbooks/build-and-deploy',
            'infrastructure/playbooks/troubleshooting',
          ],
        },
      ],
    },
    'troubleshooting',
    'releases',
  ],
};

export default sidebars;

