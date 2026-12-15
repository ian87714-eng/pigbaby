# 3D 模型庫

黑色背景的 3D 模型展示網站。左上角是模型清單，點一下就能切換；滑鼠可以 360° 旋轉觀看。

線上網址（放到 repo 根目錄、開啟 GitHub Pages 後）：
https://ian87714-eng.github.io/pigbaby/

| # | 模型 | 直接連結 |
|---|------|----------|
| 01 | 推土機小豬：毛茸茸的笑臉小豬，開著做舊的推土機 | `#pig-dozer` |
| 02 | 肌肉豬：肌肉發達、表情得意的健美豬 | `#buff-pig` |

例如 https://ian87714-eng.github.io/pigbaby/#buff-pig 會直接打開肌肉豬。

## 資料夾
- `index.html`、`main.js`：網站（Three.js）。小豬的毛是開網頁時即時長出來的
- `models/`：模型檔（.glb，Draco 壓縮）
- `thumbs/`：清單裡的縮圖
- `source/`：Blender 原始檔與產生模型的腳本（網站不需要，留著方便修改）

## 新增模型
1. 把 `.glb` 放進 `models/`，正方形縮圖放進 `thumbs/`
2. 在 `main.js` 最上面的 `MODELS` 清單加一筆（排在越前面，清單越上面；第一筆是開網頁時預設顯示的）
3. 換掉舊檔案時，把那一筆 `file` 後面的 `?v=` 數字加一，瀏覽器才不會讀到舊的快取

## 本機預覽
```
python -m http.server 8000
```
然後開 http://localhost:8000/ （不能直接雙擊 HTML）。

## 分享特定視角
網址後面加 `?cam=x,y,z&target=x,y,z`，例如
`?cam=0.25,1.3,1.9&target=0,1.45,0#pig-dozer`（推土機小豬的臉部特寫）。
