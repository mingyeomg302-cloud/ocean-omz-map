# OMZ Thickness Map (WOA23, Streamlit)

- **데이터**: NOAA World Ocean Atlas 2023, Dissolved Oxygen (annual, 1°)
- **정의**: 산소 임곗값(기본 20 µmol/kg) 미만인 구간의 최상단–최하단 깊이 차이 = OMZ 두께(m)

## Codespaces에서 실행
1) 이 레포를 Codespaces로 열면 자동으로 `pip install -r requirements.txt`가 실행됩니다.  
2) 터미널에서 아래 명령을 실행하세요:
   ```bash
   streamlit run streamlit_app.py --server.port 8501 --server.address 0.0.0.0
