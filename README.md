# KICK Scale

Phần mềm phóng to ảnh bằng AI, chạy ngay trên máy, miễn phí. Thả ảnh vào, chọn chất lượng và độ phân giải, bấm **Bắt đầu**.

Tải: **[sonbeat.github.io/kickscale](https://sonbeat.github.io/kickscale/)** (Windows; macOS Intel và chip Apple). App tự báo khi có bản mới.

- Windows: chạy GPU qua DirectML (NVIDIA, AMD, Intel đều được). macOS: CoreML. Linux: CPU.
- Thả được cả thư mục, xuất PNG ra thư mục nguồn hoặc thư mục tuỳ chọn.
- Có MCP: Claude, Cursor… gọi thẳng để tự động hoá.

## Model

Tự tải từ Hugging Face ở lần dùng đầu, lưu tại `%LOCALAPPDATA%\kickscale\models` (macOS `~/Library/Application Support/kickscale/models`, Linux `~/.local/share/kickscale/models`).

| Chất lượng | Model | Dung lượng |
|---|---|---|
| Tốt | UltraSharpV2 Lite | 28 MB |
| Cao | UltraSharpV2 | 49 MB |
| Cực cao (chỉ Windows) | [SeedVR2-3B ONNX](https://huggingface.co/kickvn/SeedVR2-3B-ONNX) | 6,6 GB |

Cực cao trên RTX 5070 12 GB: 2K 27 giây, 3K 40 giây, 4K 66 giây, VRAM đỉnh ~11,5 GB.

Độ phân giải: ×2, ×3, ×4, 2K/3K/4K (cạnh dài 2000/3000/4000 px, 3K là chuẩn ảnh bìa phát hành nhạc) hoặc tự nhập cạnh dài. Cạnh dài tối đa 8192 px.

## MCP

Vào **Cài đặt → Sao chép cấu hình** rồi dán vào file cấu hình MCP của ứng dụng:

```json
{
  "mcpServers": {
    "kickscale": { "command": "C:\\đường\\dẫn\\kickscale.exe", "args": ["--mcp"] }
  }
}
```

Claude Code: `claude mcp add kickscale -- "C:\đường\dẫn\kickscale.exe" --mcp`

Tool:

- `upscale`: `images` (file hoặc thư mục), `model` (`ultrasharp-lite` | `ultrasharp`), `resolution` (`x2`–`x4`, `2k`–`4k` hoặc số px cạnh dài, tối đa 8192), `output_dir` (bỏ trống = cạnh ảnh gốc). Trả về đường dẫn file PNG.
- `list_models`: model nào đã tải.

## Build

```sh
cargo build --release
```

Windows cần để `DirectML.dll` cạnh `kickscale.exe` (cargo tự chép vào `target/release`).

Bộ cài Windows (Inno Setup 6): `ISCC installer\kickscale.iss` → `target\installer\kickscale-setup-<version>.exe`. GitHub Actions (tag `v*`) build bộ cài Windows và `.dmg` cho Mac Apple Silicon.

## Ghi công

- [UltraSharpV2](https://huggingface.co/Kim2091/UltraSharpV2) © Kim2091, CC BY-NC-SA 4.0
- Font Google Sans Flex (OFL), icon Phosphor (MIT)
