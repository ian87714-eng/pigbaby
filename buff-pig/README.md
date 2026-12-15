# Buff Pig 3D 🐷💪

用 Blender 程式化建模的肌肉豬，透過 Three.js 在黑色背景上 360° 檢視。

## 檔案

| 路徑 | 說明 |
|---|---|
| `index.html`, `main.js` | Three.js 網頁（滑鼠拖曳旋轉、滾輪縮放、右鍵平移，閒置時自動旋轉） |
| `models/pig.glb` | 匯出的模型（Draco 壓縮，約 1 MB） |
| `blender/pig.blend` | Blender 原始檔，可繼續修改 |
| `blender/build_pig.py` | 產生模型的腳本，改參數後可重建 |

## 本機預覽

直接雙擊 `index.html` 會因為瀏覽器安全限制而讀不到模型，請開一個本機伺服器：

```
python -m http.server 8000
```

再打開 <http://localhost:8000>。

想分享特定角度，可以在網址加上 `?cam=x,y,z&target=x,y,z`，例如看臉：`?cam=1.25,1.15,3.1&target=0,1.3,1.35`（跟原圖同角度）。

## 部署到 GitHub Pages

1. 在 GitHub 建一個新 repo，把這個資料夾的所有檔案上傳（或 `git push`）。
2. Repo → **Settings → Pages** → Source 選 **Deploy from a branch**，Branch 選 `main`、資料夾 `/ (root)`，按 Save。
3. 等 1～2 分鐘，網址會是 `https://<你的帳號>.github.io/<repo 名稱>/`。

## 重新產生模型

需要 Blender 4.2 以上（以 5.2 測試）：

```
blender -b --python blender/build_pig.py -- .
```

加上 `--preview` 會另外輸出幾張預覽圖。肌肉的位置和大小都在腳本的 `E(...)` 清單裡，臉部在 `H(...)` 清單（頭部座標系，`HEAD_PITCH` 控制抬頭角度）；五官線條用原圖像素位置投射上去（`px_line`）。肌肉之間的凹槽是依 `tag` 自動算出來的，`gf` 控制凹槽深淺。
