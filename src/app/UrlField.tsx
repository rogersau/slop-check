import { type FormEvent, type RefObject } from "react";
import { LinkIcon } from "./icons";

type UrlFieldProps = {
  inputRef: RefObject<HTMLInputElement | null>;
  checkRef: RefObject<HTMLButtonElement | null>;
  value: string;
  onChange: (value: string) => void;
  onSubmit: (value: string) => void;
};

export function UrlField({ inputRef, checkRef, value, onChange, onSubmit }: UrlFieldProps) {
  function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    onSubmit(value);
  }

  return (
    <form className="url-field" onSubmit={handleSubmit}>
      <label htmlFor="url-input">Or paste a direct image link</label>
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
            placeholder="https://example.com/image.jpg"
            aria-describedby="url-help"
            value={value}
            onChange={(event) => onChange(event.target.value)}
          />
        </div>
        <button className="button" ref={checkRef} type="submit">
          Check
        </button>
      </div>
      <p id="url-help" className="field-help">
        Use a direct image link. If the site blocks access, download the original and choose the
        file.
      </p>
    </form>
  );
}
