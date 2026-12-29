import { useMemo, type FormEvent, type RefObject } from "react";
import { getSocialUrlGuidance } from "../acquisition/urlGuidance";
import { InfoIcon, LinkIcon } from "./icons";

export type UrlFieldProps = {
  inputRef: RefObject<HTMLInputElement | null>;
  checkRef: RefObject<HTMLButtonElement | null>;
  value: string;
  onChange: (value: string) => void;
  onSubmit: (value: string) => void;
  hideSocialGuidance?: boolean;
};

export function UrlField({
  inputRef,
  checkRef,
  value,
  onChange,
  onSubmit,
  hideSocialGuidance = false,
}: UrlFieldProps) {
  const socialGuidance = useMemo(() => getSocialUrlGuidance(value), [value]);
  const showSocialGuidance = Boolean(socialGuidance) && !hideSocialGuidance;

  function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    onSubmit(value);
  }

  return (
    <form className="url-field" onSubmit={handleSubmit}>
      <label htmlFor="url-input" className="visually-hidden">
        Or paste a direct image link
      </label>
      <div className="url-row">
        <div className="url-input-wrap">
          <LinkIcon />
          <input
            id="url-input"
            ref={inputRef}
            type="url"
            inputMode="url"
            autoComplete="off"
            spellCheck={false}
            placeholder="…or paste an image link"
            aria-describedby={showSocialGuidance ? "url-help url-social-guidance" : "url-help"}
            value={value}
            onChange={(event) => onChange(event.target.value)}
          />
        </div>
        <button className="button" ref={checkRef} type="submit">
          Check
        </button>
      </div>
      <p id="url-help" className="field-help">
        Links are only fetched when you press Check. We check exact file bytes — never a resized
        preview.
      </p>
      {showSocialGuidance && socialGuidance ? (
        <p
          id="url-social-guidance"
          className="clipboard-warning url-social-guidance"
          role="status"
          aria-live="polite"
          data-platform={socialGuidance.platform}
        >
          <InfoIcon />
          <span>{socialGuidance.message}</span>
        </p>
      ) : null}
    </form>
  );
}
