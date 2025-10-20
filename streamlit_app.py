# streamlit_app.py
import os
import io
import zipfile
from datetime import date

import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point
import plotly.graph_objects as go
import streamlit as st
import requests

st.set_page_config(page_title="OMZ 두께(예시) – 최소 버전", layout="wide")

# -----------------------
# 선택 폰트 (없으면 생략)
# -----------------------
def try_set_font():
    try:
        from matplotlib import font_manager, rcParams
        font_path = "./fonts/Pretendard-Bold.ttf"
        if os.path.exists(font_path):
            font_manager.fontManager.addfont(font_path)
            rcParams["font.family"] = "Pretendard"
    except Exception:
        pass

try_set_font()

st.title("🌊 OMZ(산소 최소층) 두께 시각화 – 최소 기능 (예시 데이터)")
st.caption("※ 실제 관측/재분석 자료가 아닌 **예시 데이터**입니다. 실제 데이터 연결 전 미리보기 용도입니다.")

# -----------------------
# 입력: 기간
# -----------------------
c1, c2 = st.columns(2)
with c1:
    start = st.date_input("시작일", value=date(2010, 1, 1))
with c2:
    end = st.date_input("종료일", value=date(2015, 12, 31))

if start > end:
    st.error("종료일이 시작일보다 빠릅니다. 기간을 다시 선택하세요.")
    st.stop()

# -----------------------
# Natural Earth 110m land 다운로드 + 로드 (GeoPandas 1.0 호환)
# -----------------------
NE_DIR = "./data/ne_110m_land"
NE_SHP = os.path.join(NE_DIR, "ne_110m_land.shp")

NE_URLS = [
    # 공용 미러(안정적)
    "https://naturalearth.s3.amazonaws.com/110m_physical/ne_110m_land.zip",
    # 구 도메인(가끔 리다이렉트)
    "https://www.naturalearthdata.com/http//www.naturalearthdata.com/download/110m/physical/ne_110m_land.zip",
]

@st.cache_data(show_spinner=False)
def ensure_land_data() -> bool:
    os.makedirs(NE_DIR, exist_ok=True)
    if os.path.exists(NE_SHP):
        return True
    # 다운로드 시도
    for url in NE_URLS:
        try:
            r = requests.get(url, timeout=30)
            r.raise_for_status()
            with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
                zf.extractall(NE_DIR)
            return os.path.exists(NE_SHP)
        except Exception:
            continue
    return False

@st.cache_data(show_spinner=False)
def load_land_gdf():
    ok = ensure_land_data()
    if not ok:
        return None
    gdf = gpd.read_file(NE_SHP).to_crs("EPSG:4326")
    # 남극 제외(해안선이 바다를 과도하게 덮는 문제 방지)
    if "name" in gdf.columns:
        gdf = gdf[gdf["name"] != "Antarctica"].reset_index(drop=True)
    return gdf[["geometry"]]

# -----------------------
# 격자 생성 + 바다 마스킹
# -----------------------
@st.cache_data(show_spinner=False)
def build_ocean_grid(step_deg=2.0, lat_min=-70, lat_max=70):
    lats = np.arange(lat_min, lat_max + step_deg, step_deg)
    lons = np.arange(-180, 180, step_deg)
    lon_grid, lat_grid = np.meshgrid(lons, lats)
    df = pd.DataFrame({"lat": lat_grid.ravel(), "lon": lon_grid.ravel()})
    gdf_pts = gpd.GeoDataFrame(
        df, geometry=[Point(xy) for xy in zip(df["lon"], df["lat"])], crs="EPSG:4326"
    )

    land = load_land_gdf()
    if land is None:
        # 해양 필터 실패 → 전체 격자 반환 (경고)
        return gdf_pts, False

    # 육지와 공간결합 → 육지 위 점 제거
    joined = gpd.sjoin(gdf_pts, land, how="left", predicate="within")
    ocean_pts = joined[joined["index_right"].isna()].copy()
    ocean_pts = ocean_pts.drop(columns=["index_right"], errors="ignore")
    return ocean_pts[["lat", "lon", "geometry"]].reset_index(drop=True), True

ocean_points, ocean_mask_ok = build_ocean_grid(step_deg=2.0, lat_min=-70, lat_max=70)

if not ocean_mask_ok:
    st.warning("⚠️ Natural Earth ‘land’ 데이터를 내려받지 못해 **해양 필터를 해제**하고 전체 격자를 표시합니다.")

# -----------------------
# 예시 OMZ 두께 생성 (기간 반영)
# -----------------------
@st.cache_data(show_spinner=False)
def simulate_omz_thickness(lat: np.ndarray, lon: np.ndarray, start_: date, end_: date) -> pd.DataFrame:
    days = (end_ - start_).days + 1
    seed = 42 + (days % 997)
    rng = np.random.default_rng(seed)

    lat_term = 300 + 150 * np.cos(np.radians(lat))
    lon_wave = 60 * np.sin(np.radians(lon * 2.0))
    scale = 1.0 + min(days, 3650) / 36500.0  # 최대 +10%
    noise = rng.normal(0, 30, size=lat.shape)

    thickness = np.clip((lat_term + lon_wave + noise) * scale, 20, 800)
    return pd.DataFrame({"lat": lat, "lon": lon, "omz_thickness_m": thickness})

df_omz = simulate_omz_thickness(
    ocean_points["lat"].to_numpy(), ocean_points["lon"].to_numpy(), start, end
)

# -----------------------
# 지도 시각화
# -----------------------
@st.cache_data(show_spinner=False)
def make_map(df: pd.DataFrame):
    fig = go.Figure()
    fig.add_trace(
        go.Scattergeo(
            lon=df["lon"],
            lat=df["lat"],
            mode="markers",
            marker=dict(
                size=4,
                color=df["omz_thickness_m"],
                colorscale="Viridis",
                cmin=df["omz_thickness_m"].min(),
                cmax=df["omz_thickness_m"].max(),
                colorbar=dict(title="OMZ 두께 (m)"),
            ),
            hovertemplate=(
                "위도: %{lat:.1f}°<br>경도: %{lon:.1f}°<br>"
                "OMZ 두께: %{marker.color:.0f} m<extra></extra>"
            ),
            name="OMZ 두께(예시)",
        )
    )
    fig.update_geos(
        projection_type="natural earth",
        showcountries=True,
        showcoastlines=True,
        showland=True,
        landcolor="#ECECEC",
        showocean=True,
        oceancolor="#DDEEFF",
        lataxis_showgrid=True,
        lonaxis_showgrid=True,
    )
    fig.update_layout(margin=dict(l=0, r=0, t=0, b=0), height=650)
    return fig

st.subheader("세계 지도에서 본 OMZ 두께 (예시)")
st.plotly_chart(make_map(df_omz), use_container_width=True)

# -----------------------
# 데이터 다운로드
# -----------------------
st.subheader("데이터 내보내기")
st.caption("현재 표는 예시 데이터입니다. 실제 데이터 연결 시 동일 형식으로 제공할 수 있습니다.")
st.download_button(
    label="CSV 다운로드 (예시 OMZ 두께)",
    data=df_omz.to_csv(index=False).encode("utf-8"),
    file_name="omz_thickness_example.csv",
    mime="text/csv",
)

# -----------------------
# 안내
# -----------------------
with st.expander("ℹ️ 참고 및 다음 단계"):
    st.markdown(
        """
- GeoPandas 1.0 이후 내장 데이터셋이 제거되어, Natural Earth 110m **land**를 런타임에 다운로드해 사용합니다.
- 만약 다운로드가 차단되면 해양 필터가 해제된 상태로 전체 격자를 표시합니다.
- 다음 단계에서 NOAA / WOA / BGC-Argo의 DO로 OMZ 상·하한 깊이를 계산해 실제 두께를 반영할 수 있습니다.
        """
    )
