export default function ImageGallery({ images, selectedImage, onSelect }) {
  return (
    <div
      className="image-gallery"
      style={{ display: "flex", gap: 12, flexWrap: "wrap", marginBottom: 16 }}
    >
      {images.map((img) => {
        const isSelected = selectedImage === img.id;
        return (
          <button
            key={img.id}
            onClick={() => onSelect(img.id)}
            style={{
              border: isSelected ? "2px solid #4f46e5" : "1px solid #ccc",
              padding: 4,
              background: "transparent",
              cursor: "pointer"
            }}
          >
            <img
              src={img.thumb_url || img.preview_url}
              alt={img.id}
              width={96}
              height={96}
              style={{ objectFit: "cover", display: "block" }}
            />
            <div style={{ fontSize: 12, marginTop: 4 }}>{img.id}</div>
          </button>
        );
      })}
    </div>
  );
}

  