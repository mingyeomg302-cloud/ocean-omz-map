# streamlit_app.py
import os
import io
import zipfile
from datetime import date
import subprocess, sys

import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point
import plotly.graph_objects as go
import streamlit as st
import requests

# -----------------------
# xarray & netCDF4 자동 설치 (최초 1회)
# 설치 후 st.stop()으로 즉시 종료 → 다음 실행에서 import 성공
# -----------------------
try:
    import xarray as xr
except ModuleNotFoundError:
    st.warning("🔧 xarray 또는 netCDF4가 없습니다. 설치 중입니다…")
    try:
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "xarray>=2023.12", "netCDF4>=1.6.5", "cftime>=1.6.0"],
            check=True,
        )
        st.success("✅ 설치 완료! 앱을 다시 시작합니다.")
    except Exception as e:
        st.error(f"자동 설치 실패: {e}\n터미널에서 직접 실행: pip install xarray netCDF4 cftime")
    st.stop()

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
    "NOAA World Ocean Atlas 2023 연평균(1965–2022) 용존산소로 OMZ 두께를 계산합니다. "
    "(1° 격자, 표준수심)  네트워크 상태에 따라 최초 로딩에 시간이 걸릴 수 있습니다."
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
# (옵션) Natural Earth 110m land — 지도 배경용
# -----------------------
NE_DIR = "./data/ne_110m_land"
NE_SHP = os.path.join(NE_DIR, "ne_110m_land.shp")
NE_URLS = [
    "https://naturalearth.s3.amazonaws.com/110m_physical/ne_110m_land.zip",
    "https://www.naturalearthdata.com/http//www.naturalearthdata.com/download/110m/physical/ne_110m_land.zip",
]

@st.cache_data(show_spinner=False)
def ensure_land_data() -> bool:
    os.makedirs(NE_DIR, exist_ok=True)
    if os.path.exists(NE_SHP):
        return True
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
    if "name" in gdf.columns:
        gdf = gdf[gdf["name"] != "Antarctica"].reset_index(drop=True)
    return gdf[["geometry"]]

# -----------------------
# WOA23 산소 데이터 (연평균, 1°) — 올바른 파일 + 시간 디코딩 회피
# -----------------------
WOA23_NETCDF_URL = (
    "https://www.ncei.noaa.gov/data/oceans/woa/WOA23/DATA/oxygen/netcdf/all/1.00/"
    "woa23_all_o00_01.nc"   # analyzed mean (o00), 1° grid (_01)
)

@st.cache_data(show_spinner=True)
def load_woa23_o2_all_annual() -> tuple[xr.Dataset, str]:
    """
    연평균(1965–2022) 1° 격자 산소 NetCDF 로드.
    time 좌표는 'months since 1965-01-01' → decode_times=False로 안전하게 연다.
    """
    cache_path = "./data/woa23_all_o00_01.nc"
    os.makedirs("./data", exist_ok=True)
    if not os.path.exists(cache_path):
        st.info("WOA23 NetCDF 다운로드 중… (최초 1회)")
        r = requests.get(WOA23_NETCDF_URL, timeout=180)
        r.raise_for_status()
        with open(cache_path, "wb") as f:
            f.write(r.content)

    # ★ time 디코딩 오류 방지
    ds = xr.open_dataset(cache_path, decode_times=False)

    # 변수명 후보(배포본에 따라 다름)
    var_candidates = ["o_an", "O_an", "oxygen", "OXYGEN", "o_mn", "O_mn"]
    ovar = next((v for v in var_candidates if v in ds.data_vars), None)
    if ovar is None:
        raise RuntimeError(f"용존산소 변수명을 찾지 못했습니다. 후보: {var_candidates}")

    # 좌표명 표준화
    rename_map = {}
    if "latitude" in ds.coords and "lat" not in ds.coords:
        rename_map["latitude"] = "lat"
    if "longitude" in ds.coords and "lon" not in ds.coords:
        rename_map["longitude"] = "lon"
    if "Depth" in ds.coords and "depth" not in ds.coords:
        rename_map["Depth"] = "depth"
    if rename_map:
        ds = ds.rename(rename_map)

    # 누락 coords 보정
    for c in ["lat", "lon", "depth"]:
        if c not in ds.coords and c in ds.dims:
            ds = ds.assign_coords({c: np.arange(ds.dims[c])})

    return ds, ovar

@st.cache_data(show_spinner=True)
def compute_omz_thickness_from_ds(o2_threshold_umolkg: float) -> pd.DataFrame:
    ds, ovar = load_woa23_o2_all_annual()

    # DataArray 준비 + time 처리
    da = ds[ovar].squeeze(drop=True)  # 크기1 차원 제거
    if "time" in da.dims:
        if da.sizes.get("time", 1) == 1:
            da = da.isel(time=0)
        else:
            da = da.mean("time", skipna=True)

    # 차원 정렬
    for d in ["depth", "lat", "lon"]:
        if d not in da.dims:
            raise RuntimeError(f"예상 차원 '{d}' 이(가) 없습니다: {da.dims}")
    da = da.transpose("depth", "lat", "lon")

    depths = ds["depth"].values.astype(float)  # m
    arr = da.values  # depth x lat x lon

    # 임곗값 미만 마스크
    mask = (arr < o2_threshold_umolkg) & np.isfinite(arr)
    any_true = mask.any(axis=0)  # (lat, lon)

    # 두께 계산: 첫 True ~ 끝 True 깊이차
    first_idx = np.argmax(mask, axis=0)  # 첫 True
    last_idx = mask.shape[0] - 1 - np.argmax(mask[::-1, :, :], axis=0)  # 끝 True
    thickness = np.zeros_like(any_true, dtype=float)
    if any_true.any():
        top = depths[first_idx[any_true]]
        bottom = depths[last_idx[any_true]]
        thickness[any_true] = np.clip(bottom - top, a_min=0, a_max=None)

    # 좌표
    lats = ds["lat"].values
    lons = ds["lon"].values

    # 경도 0–360 → -180–180 변환(필요 시) + 데이터 정렬
    if np.nanmin(lons) >= 0 and np.nanmax(lons) > 180:
        lons = ((lons + 180) % 360) - 180
        sort_idx = np.argsort(lons)
        lons = lons[sort_idx]
        thickness = thickness[:, sort_idx]

    # DataFrame
    lon_grid, lat_grid = np.meshgrid(lons, lats)
    df = (
        pd.DataFrame(
            {"lat": lat_grid.ravel(), "lon": lon_grid.ravel(), "omz_thickness_m": thickness.ravel()}
        )
        .replace([np.inf, -np.inf], np.nan)
        .dropna(subset=["omz_thickness_m"])
    )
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
            hovertemplate="위도 %{lat:.1f}°<br>경도 %{lon:.1f}°<br>OMZ 두께 %{marker.color:.0f} m<extra></extra>",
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
# 실행
# -----------------------
with st.spinner("WOA23 산소 자료 다운로드/계산 중…"):
    try:
        df_o2 = compute_omz_thickness_from_ds(o2_threshold)

        st.subheader("세계 지도에서 본 OMZ 두께 (WOA23 연평균, 1°)")
        st.plotly_chart(make_map(df_o2), use_container_width=True)

        # CSV 다운로드
        st.subheader("데이터 내보내기")
        st.caption("열: lat, lon, omz_thickness_m (WOA23 연평균 산소 기반 OMZ 두께)")
        st.download_button(
            label="CSV 다운로드 (OMZ 두께, WOA23)",
            data=df_o2.to_csv(index=False).encode("utf-8"),
            file_name=f"omz_thickness_woa23_{int(o2_threshold)}umolkg.csv",
            mime="text/csv",
        )

    except Exception as e:
        st.error("WOA23 데이터를 불러오거나 해석하는 과정에서 오류가 발생했습니다.\n\n"
                 f"자세한 내용: {e}")
        st.stop()

# -----------------------
# 안내
# -----------------------
with st.expander("ℹ️ 참고 및 다음 단계"):
    st.markdown(
        """
- **OMZ 정의**: 용존산소가 설정 임곗값(기본 20 µmol/kg) 미만인 수심 구간의 최상단–최하단 깊이 차이를 두께(m)로 정의.
- **확장 아이디어**: 계절/월 선택, 특정 수심 영역 제한(예: 100–1500 m), BGC-Argo 시계열 결합, 임곗값 범위 스윕 등.
        """
    )
