import React from 'react';
import styles from './IframeEmbed.module.css';

interface IframeEmbedProps {
  src: string;
  title: string;
  height?: string;
  linkText?: string;
}

export default function IframeEmbed({
  src,
  title,
  height = '800px',
  linkText = 'Open in new tab',
}: IframeEmbedProps) {
  return (
    <div className={styles.container}>
      <iframe
        src={src}
        width="100%"
        height={height}
        className={styles.iframe}
        title={title}
      />
      <p className={styles.link}>
        <a href={src} target="_blank" rel="noopener noreferrer">
          {linkText}
        </a>
      </p>
    </div>
  );
}

