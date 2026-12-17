# U-Nesting 데모

| 경로 | 내용 |
|------|------|
| `web/` | WebAssembly 빌드로 도는 웹 데모 — 2D 네스팅, 3D 적재, 절단 경로. `main` 에 올라가면 GitHub Pages 로 배포된다 |
| `nesting_ui.py` | 데스크톱 UI (tkinter). SigmaNest XML 이나 JSON 을 열어 벤치마크 도구로 배치하고 결과를 그린다 |
| `nesting_viewer.html` · `server.py` · `start.ps1` | 브라우저 뷰어와 벤치마크 도구를 부르는 로컬 서버 |
| `sigmanest_to_json.py` | SigmaNest XML → U-Nesting JSON 변환기 |
| `sample_parts.json` · `simple_test.json` · `triangle_test.json` | 예제 데이터 |

## 웹 데모를 로컬에서 열기

```bash
wasm-pack build crates/wasm --target web --out-dir ../../demo/web/pkg
python -m http.server 8000 -d demo/web
```

페이지가 보내는 요청은 `web/request.js` 가 만들고, `web/test/wasm_runtime_smoke.mjs` 가 같은 요청을
모든 프리셋 · 전략으로 실행한다.

```bash
node --test demo/web/test/wasm_runtime_smoke.mjs
```

## SigmaNest XML 을 배치하기

```bash
python demo/sigmanest_to_json.py parts.xml parts.json
cargo run --release -p u-nesting-benchmark --bin bench-runner -- run-file parts.json -s nfp -t 30
```

변환기가 하는 일: `TSNLine` · `TSNArc` 좌표 추출, 호를 폴리라인으로(16 구간), 세그먼트를 폐곡선으로 잇기.
읽는 구조:

```
TSNPart
├── PartName
├── AbsAngles            허용 회전, "0,90,180,270"
├── DList
│   ├── TSNContour       OutSideC=True  → 외곽선
│   └── TSNContour       OutSideC=False → 홀
└── WOList
    └── TSNWorkOrder
        └── QtyOrdered   수량
```

홀은 읽지만 JSON 에는 싣지 않는다(`simple_polygon` 형식에 홀이 없다).
