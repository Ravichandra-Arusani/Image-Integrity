import { useRef, useState } from "react";

interface FileDropzoneProps {
  file: File | null;
  onChange: (file: File | null) => void;
  disabled?: boolean;
}

export function FileDropzone({ file, onChange, disabled = false }: FileDropzoneProps) {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [isDragging, setIsDragging] = useState(false);

  return (
    <section
      className={`dropzone ${isDragging ? "dragging" : ""} ${disabled ? "disabled" : ""}`}
      onDragOver={(event) => {
        event.preventDefault();
        if (!disabled) {
          setIsDragging(true);
        }
      }}
      onDragLeave={() => setIsDragging(false)}
      onDrop={(event) => {
        event.preventDefault();
        setIsDragging(false);
        if (disabled) {
          return;
        }
        const nextFile = event.dataTransfer.files[0];
        onChange(nextFile ?? null);
      }}
    >
      <input
        ref={inputRef}
        type="file"
        accept=".jpg,.jpeg,.png,image/jpeg,image/png"
        className="sr-only"
        disabled={disabled}
        onChange={(event) => onChange(event.target.files?.[0] ?? null)}
      />
      <p className="dropzone-title">{file ? file.name : "Drop a face photo here"}</p>
      <p className="dropzone-copy">
        JPG, JPEG, PNG up to 10 MB and 40 megapixels (64–8192 px per side). Use one clear primary face.
      </p>
      <div className="dropzone-actions">
        <button type="button" onClick={() => inputRef.current?.click()} disabled={disabled}>
          Choose file
        </button>
        <button type="button" className="secondary" onClick={() => onChange(null)} disabled={!file}>
          Clear
        </button>
      </div>
    </section>
  );
}

