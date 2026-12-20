import type {ReactNode} from 'react';
import useBaseUrl from '@docusaurus/useBaseUrl';
import styles from './IframeEmbed.module.css';

interface IframeEmbedProps {
  /** Path of a static page, e.g. `/backend/api.html` (baseUrl is prepended). */
  src: string;
  title: string;
  height?: string;
  linkText?: string;
}

/** Embed a generated static page (Redoc, Sphinx) with an "open in new tab" link. */
export default function IframeEmbed({
  src,
  title,
  height = '800px',
  linkText = 'Open in new tab',
}: IframeEmbedProps): ReactNode {
  const url = useBaseUrl(src);
  return (
    <div className={styles.container}>
      <iframe src={url} width="100%" height={height} className={styles.iframe} title={title} />
      <p className={styles.link}>
        <a href={url} target="_blank" rel="noopener noreferrer">
          {linkText}
        </a>
      </p>
    </div>
  );
}
