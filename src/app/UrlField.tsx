import { type FormEvent, type RefObject } from "react";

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
        <input
          id="url-input"
          ref={inputRef}
          type="url"
          inputMode="url"
          autoComplete="off"
          spellCheck={false}
          placeholder="https://"
          value={value}
          onChange={(event) => onChange(event.target.value)}
        />
        <button ref={checkRef} type="submit">
          Check
        </button>
      </div>
    </form>
  );
}
