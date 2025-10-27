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

# 새로 추가
import xarray as xr

st.set_page_config(page_title="OMZ 두께(실제 데이터) – 최소 버전", layout="wide")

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

st.title("🌊 OMZ(산소 최소층) 두께 시각화 – 실제 데이터 (WOA23)")
st.caption(
    "NOAA World Ocean Atlas 2023 연평균(1965–2022) 용존산소를 이용해 OMZ 두께를 계산합니다."
    " (데이터: 1° 격자, 표준수심)  "
    "출처: WOA23 산소 자료 안내 페이지와 다운로드 링크. "
    "네트워크 상태에 따라 첫 로딩에 수 분이 걸릴 수 있습니다."
)

# -----------------------
# 입력: 기간(표현용) + 임곗값
# -----------------------
c1, c2, c3 = st.columns(3)
with c1:
    start = st.date_input("시작일(표현용)", value=date(2010, 1, 1))
with c2:
    end = st.date_input("종료일(표현용)", value=date(2015, 12, 31))
with c3:
    o2_threshold = st.number_input("OMZ 임곗값 (µmol/kg)", value=20.0, min_value=1.0, max_value=100.0, step=1.0)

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
            r = requests.get(url, timeout=60)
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
# 격자 생성 + 바다 마스킹 (2° 격자 표출용)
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
# 실제 데이터 불러오기 (WOA23 산소, 연평균, 1°)
# -----------------------
# 공식 안내/접근 페이지:
# - 데이터 접근(산소, 1°): https://www.ncei.noaa.gov/access/world-ocean-atlas-2023/bin/woa23oxnu.pl?parameterOption=o
# - WOA23 제품 개요: https://www.ncei.noaa.gov/products/world-ocean-atlas
# (위 문서에 연/계절/월별, 격자(1°, 0.25°), 변수(o_an 등)와 파일 구조가 정리되어 있습니다.)

WOA23_NETCDF_URL = (
    "https://www.ncei.noaa.gov/data/oceans/woa/WOA23/DATA/oxygen/netcdf/all/1.00/"
    "woa23_all_o_annual_1.00.nc"
)

@st.cache_data(show_spinner=True)
def load_woa23_o2_all_annual() -> xr.Dataset:
    """
    연평균(1965–2022) 1° 격자 산소 NetCDF 로드.
    가급적 NetCDF 단일 파일을 사용(속도/일관성). 실패 시 예외를 올림.
    """
    # stream=True 로 내려받아 파일 캐싱
    cache_path = "./data/woa23_all_o_annual_1.00.nc"
    os.makedirs("./data", exist_ok=True)
    if not os.path.exists(cache_path):
        r = requests.get(WOA23_NETCDF_URL, timeout=120)
        r.raise_for_status()
        with open(cache_path, "wb") as f:
            f.write(r.content)

    ds = xr.open_dataset(cache_path)
    # 변수명 방어적 선택 (WOA 버전에 따라 대소문자/접미어 차이)
    var_candidates = ["o_an", "O_an", "oxygen", "OXYGEN", "o_mn", "O_mn"]
    ovar = None
    for v in var_candidates:
        if v in ds.data_vars:
            ovar = v
            break
    if ovar is None:
        raise RuntimeError(f"용존산소 변수명을 찾지 못했습니다. 후보: {var_candidates}")

    # 좌표명 표준화
    # depth, lat, lon 이름이 다르면 맞춰줌
    rename_map = {}
    for cand, std in [("latitude", "lat"), ("Latitude", "lat"), ("y", "lat"),
                      ("longitude", "lon"), ("Longitude", "lon"), ("x", "lon"),
                      ("depth", "depth"), ("Depth", "depth"), ("z", "depth")]:
        if cand in ds.coords and std not in ds.coords:
            rename_map[cand] = std
    if rename_map:
        ds = ds.rename(rename_map)

    # 일부 배포본은 coords 가 dims 로만 존재할 수 있음
    for c in ["lat", "lon", "depth"]:
        if c not in ds.coords and c in ds.dims:
            ds = ds.assign_coords({c: np.arange(ds.dims[c])})

    return ds, ovar

@st.cache_data(show_spinner=True)
def compute_omz_thickness_from_ds(o2_threshold_umolkg: float) -> pd.DataFrame:
    ds, ovar = load_woa23_o2_all_annual()
    # DataArray: depth x lat x lon (혹은 변형)
    da = ds[ovar]

    # 차원 정렬
    for d in ["depth", "lat", "lon"]:
        if d not in da.dims:
            raise RuntimeError(f"예상 차원 '{d}' 이(가) 없습니다: {da.dims}")
    da = da.transpose("depth", "lat", "lon")

    depths = ds["depth"].values.astype(float)  # m
    # 마스크: 산소 < 임계값
    arr = da.values
    mask = (arr < o2_threshold_umolkg) & np.isfinite(arr)

    # 격자별( lat, lon )로 True 가 존재하는지
    any_true = mask.any(axis=0)  # shape: (lat, lon)

    # 첫 True index, 끝 True index (없는 경우 0/끝을 돌려줄 수 있으므로 후처리)
    # 첫 True
    first_idx = np.argmax(mask, axis=0)  # (lat, lon)
    # 끝 True: 뒤집어서 첫 True
    last_idx = mask.shape[0] - 1 - np.argmax(mask[::-1, :, :], axis=0)

    # 없는 곳은 두께 0
    thickness = np.zeros_like(any_true, dtype=float)
    valid = any_true

    # 깊이값으로 변환
    if valid.any():
        top = depths[first_idx[valid]]
        bottom = depths[last_idx[valid]]
        # 음수/비정상 방지
        thickness_vals = np.clip(bottom - top, a_min=0, a_max=None)
        thickness[valid] = thickness_vals

    # DataFrame 생성
    lats = ds["lat"].values
    lons = ds["lon"].values
    lon_grid, lat_grid = np.meshgrid(lons, lats)
    df = pd.DataFrame(
        {
            "lat": lat_grid.ravel(),
            "lon": lon_grid.ravel(),
            "omz_thickness_m": thickness.ravel(),
        }
    )

    # 결측/비해양 제거(기본적으로 결측이 육지인 경우가 많지만, 우리가 가진 해양 마스크와 교차)
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=["omz_thickness_m"])
    return df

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
                cmin=max(0.0, float(df["omz_thickness_m"].min())),
                cmax=float(df["omz_thickness_m"].max()),
                colorbar=dict(title="OMZ 두께 (m)"),
            ),
            hovertemplate=(
                "위도: %{lat:.1f}°<br>경도: %{lon:.1f}°<br>"
                "OMZ 두께: %{marker.color:.0f} m<extra></extra>"
            ),
            name="OMZ 두께(WOA23)",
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

# -----------------------
# 실제 계산 실행
# -----------------------
with st.spinner("WOA23 산소 자료 다운로드/계산 중…"):
    try:
        df_o2 = compute_omz_thickness_from_ds(o2_threshold)
        # (옵션) 표출 격자 해상도 맞춤: 2° 간격 포인트에 최근접 매칭
        # 빠른 근사 매칭
        df_show = ocean_points.copy()
        # 최근접 격자 좌표(1° 그리드)로 스냅
        df_show["lat_snap"] = df_show["lat"].round(0).clip(-89, 89)
        # 경도 스냅: -180~179
        df_show["lon_snap"] = ((df_show["lon"] + 180).round(0) - 180).clip(-180, 179)

        # 조인
        df_merged = pd.merge(
            df_show,
            df_o2.rename(columns={"lat": "lat_snap", "lon": "lon_snap"}),
            on=["lat_snap", "lon_snap"],
            how="left",
        )

        # 지도
        st.subheader("세계 지도에서 본 OMZ 두께 (WOA23 연평균, 1°)")
        st.plotly_chart(
            make_map(df_merged.dropna(subset=["omz_thickness_m"])),
            use_container_width=True,
        )

        # -----------------------
        # 데이터 다운로드
        # -----------------------
        st.subheader("데이터 내보내기")
        st.caption(
            "현재 표는 WOA23 실제 연평균 산소로 계산한 OMZ 두께입니다. "
            "열: lat, lon, omz_thickness_m"
        )
        st.download_button(
            label="CSV 다운로드 (OMZ 두께, WOA23)",
            data=df_o2.to_csv(index=False).encode("utf-8"),
            file_name=f"omz_thickness_woa23_{int(o2_threshold)}umolkg.csv",
            mime="text/csv",
        )

    except Exception as e:
        st.error(
            "WOA23 데이터를 불러오거나 해석하는 과정에서 오류가 발생했습니다. "
            f"자세한 내용: {e}"
        )
        st.stop()

# -----------------------
# 안내
# -----------------------
with st.expander("ℹ️ 참고 및 다음 단계"):
    st.markdown(
        """
- **데이터 출처(공식)**  
  - WOA23 제품 페이지(개요/문서): NOAA NCEI World Ocean Atlas 2023 소개 및 문서.  
  - 산소(1° 격자) 연/계절/월 자료 선택 및 다운로드: WOA23 Data → Dissolved Oxygen.
- **OMZ 정의**: 용존산소가 임곗값(기본 20 µmol/kg) 미만인 수심 범위를 찾아 **최상단–최하단 깊이 차이**를 두께로 사용했습니다.  
  (더 정교하게는 임계 교차깊이 보간, 불연속 다중층 처리 등이 가능)
- **고급화 아이디어**
  1) 임곗값 슬라이더(10–60)와 수심 범위 제한(예: 100–1500 m)  
  2) 계절/월별 선택(동일 NetCDF 또는 월별 파일 사용)  
  3) BGC-Argo/GOBAI-O₂ 등 시계열 제품 접목(추세/변동성)
        """
    )
