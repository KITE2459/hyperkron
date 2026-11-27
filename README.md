# hyperkron (MIDI → NBS only)

[thomas-xin/hyperchoron](https://github.com/thomas-xin/hyperchoron) 1.1.17 (MIT) 에서 **MIDI를 읽어 Minecraft 노트블록 `.nbs` 파일을 쓰는 부분만** 남긴 경량판입니다.
입력은 `.mid` / `.midi`, 출력은 `.nbs`뿐이고, 다른 포맷(tracker, 오디오, litematic/schem, 시트, DAW 변환 등)과 그에 필요한 라이브러리는 모두 제거했습니다.
원본에서 바뀐 변환 동작(박자 격자 선택과 정수 템포, 세기 곡선, CC11, 레이어 분리 등)은 프로젝트 루트의 `CLAUDE.md`에 정리돼 있습니다.

## 사용

```powershell
cd hyperkron
python -m hyperkron -i 곡.mid -o 곡.nbs                # 한 곡
python -m hyperkron -i 곡1.mid 곡2.mid -o 출력폴더      # 여러 곡 (폴더도 가능: 폴더 안의 .mid/.midi 전부)
python -m hyperkron -h                                  # 옵션
```

- 의존성: `numpy`, `pynbs`, `py_midicsv`, `tqdm` (`pip install numpy pynbs py_midicsv tqdm`).
- `hyperkron/fastmidi.pyd`는 Rust 확장(`src/`, `Cargo.toml`)으로 만든 빠른 MIDI 파서입니다. 없거나 템포 이벤트가 없는 MIDI는 `py_midicsv`로 처리합니다.
- 설정 값은 `hyperkron/mappings.py`의 `nbs_gains`, `nbs_tuning`에 있고, 환경 변수 `HYPERCHORON_TUNE`(JSON)으로 한 번만 덮어쓸 수 있습니다.
- NBS를 소리로 확인하는 렌더러는 변환기와 분리돼 프로젝트 루트의 `analysis/render_nbs.py`에 있습니다.

원본 전체 코드는 `old/hyperkron_full/`에 보관돼 있습니다. 라이선스는 `LICENSE`를 따릅니다.
