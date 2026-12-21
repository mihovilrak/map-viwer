/**
 * Square icon button for toolbars.
 *
 * @module
 */

import { Icon, type IconName } from "./Icons";

/** Props of {@link ToolButton}. */
export type ToolButtonProps = {
  icon: IconName;
  /** Tooltip and accessible name. */
  label: string;
  onClick: () => void;
  disabled?: boolean;
  /** Makes this an on/off button. */
  pressed?: boolean;
};

/** An icon-only toolbar button. */
export function ToolButton(props: ToolButtonProps) {
  const { icon, label, onClick, disabled, pressed } = props;
  return (
    <button
      type="button"
      class="tool-button"
      title={label}
      aria-label={label}
      aria-pressed={pressed}
      onClick={onClick}
      disabled={disabled}
    >
      <Icon name={icon} />
    </button>
  );
}
