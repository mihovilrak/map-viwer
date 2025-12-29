import React from 'react';
import ComponentCreator from '@docusaurus/ComponentCreator';

export default [
  {
    path: '/docs',
    component: ComponentCreator('/docs', '3b7'),
    routes: [
      {
        path: '/docs',
        component: ComponentCreator('/docs', '692'),
        routes: [
          {
            path: '/docs',
            component: ComponentCreator('/docs', 'd86'),
            routes: [
              {
                path: '/docs/backend/api',
                component: ComponentCreator('/docs/backend/api', '24e'),
                exact: true,
                sidebar: "tutorialSidebar"
              },
              {
                path: '/docs/backend/introduction',
                component: ComponentCreator('/docs/backend/introduction', 'd8d'),
                exact: true,
                sidebar: "tutorialSidebar"
              },
              {
                path: '/docs/database/migrations',
                component: ComponentCreator('/docs/database/migrations', '0e0'),
                exact: true,
                sidebar: "tutorialSidebar"
              },
              {
                path: '/docs/database/postgis-reference',
                component: ComponentCreator('/docs/database/postgis-reference', '2ea'),
                exact: true,
                sidebar: "tutorialSidebar"
              },
              {
                path: '/docs/database/schema',
                component: ComponentCreator('/docs/database/schema', 'f55'),
                exact: true,
                sidebar: "tutorialSidebar"
              },
              {
                path: '/docs/frontend/',
                component: ComponentCreator('/docs/frontend/', '602'),
                exact: true
              },
              {
                path: '/docs/frontend/api-reference',
                component: ComponentCreator('/docs/frontend/api-reference', 'fd6'),
                exact: true,
                sidebar: "tutorialSidebar"
              },
              {
                path: '/docs/frontend/functions/App',
                component: ComponentCreator('/docs/frontend/functions/App', 'bd9'),
                exact: true,
                sidebar: "tutorialSidebar"
              },
              {
                path: '/docs/frontend/introduction',
                component: ComponentCreator('/docs/frontend/introduction', '2e3'),
                exact: true,
                sidebar: "tutorialSidebar"
              },
              {
                path: '/docs/frontend/type-aliases/LayerMetadata',
                component: ComponentCreator('/docs/frontend/type-aliases/LayerMetadata', '9db'),
                exact: true,
                sidebar: "tutorialSidebar"
              },
              {
                path: '/docs/infrastructure/architecture',
                component: ComponentCreator('/docs/infrastructure/architecture', 'daf'),
                exact: true,
                sidebar: "tutorialSidebar"
              },
              {
                path: '/docs/infrastructure/nginx-config',
                component: ComponentCreator('/docs/infrastructure/nginx-config', '49b'),
                exact: true,
                sidebar: "tutorialSidebar"
              },
              {
                path: '/docs/infrastructure/playbooks/build-and-deploy',
                component: ComponentCreator('/docs/infrastructure/playbooks/build-and-deploy', '3a6'),
                exact: true,
                sidebar: "tutorialSidebar"
              },
              {
                path: '/docs/infrastructure/playbooks/troubleshooting',
                component: ComponentCreator('/docs/infrastructure/playbooks/troubleshooting', '817'),
                exact: true,
                sidebar: "tutorialSidebar"
              },
              {
                path: '/docs/overview',
                component: ComponentCreator('/docs/overview', '2b2'),
                exact: true,
                sidebar: "tutorialSidebar"
              },
              {
                path: '/docs/quickstart',
                component: ComponentCreator('/docs/quickstart', '79e'),
                exact: true,
                sidebar: "tutorialSidebar"
              },
              {
                path: '/docs/releases',
                component: ComponentCreator('/docs/releases', 'b59'),
                exact: true,
                sidebar: "tutorialSidebar"
              },
              {
                path: '/docs/troubleshooting',
                component: ComponentCreator('/docs/troubleshooting', 'e02'),
                exact: true,
                sidebar: "tutorialSidebar"
              }
            ]
          }
        ]
      }
    ]
  },
  {
    path: '/',
    component: ComponentCreator('/', 'e5f'),
    exact: true
  },
  {
    path: '*',
    component: ComponentCreator('*'),
  },
];
