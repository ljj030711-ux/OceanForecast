import xarray as xr
import numpy as np
import pandas as pd
import os

class NCConverter:
    @staticmethod
    def inspect_nc(file_path):
        """
        查看 .nc 文件结构、维度、变量、属性，并显示部分数据样例
        """
        print(f"🔍 正在读取文件: {file_path}")
        ds = xr.open_dataset(file_path, engine="netcdf4")

        print("\n📂 === 文件概览 ===")
        print(ds)

        # 输出维度信息
        print("\n📏 === 维度信息 ===")
        for name, dim in ds.dims.items():
            print(f"{name}: {dim}")

        # 输出变量信息
        print("\n🔢 === 变量信息 ===")
        for var in ds.data_vars:
            print(f"\n变量名: {var}")
            print(f"维度: {ds[var].dims}")
            print(f"形状: {ds[var].shape}")
            print(f"属性: {ds[var].attrs}")
            vals = ds[var].values
            print(f"📊 数据样例(前1/3):\n{vals[:max(1, vals.shape[0]//3)]}")

        # 输出经纬度
        print("\n🌍 经纬度范围:")
        if 'latitude' in ds:
            print("纬度:", ds['latitude'].values)
        if 'longitude' in ds:
            print("经度:", ds['longitude'].values)

        ds.close()
        print("\n✅ 文件查看完成。")

    # =====================================================
    @staticmethod
    def check_valid_time(file_path):
        """
        检查 valid_time 时间间隔是否连续
        """
        ds = xr.open_dataset(file_path, engine="netcdf4")
        if 'valid_time' not in ds:
            print("⚠️ 此文件中没有 valid_time 变量。")
            return
        vt = pd.to_datetime(ds['valid_time'].values)
        diff = vt.to_series().diff().dropna()
        print(f"时间共 {len(vt)} 个点, 起始: {vt[0]}, 结束: {vt[-1]}")
        print("\n⏱ 时间间隔统计:")
        print(diff.describe())
        print("\n最常见的间隔:")
        print(diff.value_counts().head(5))
        ds.close()

    # =====================================================
    @staticmethod
    def merge_and_crop_nc(file_list, output_path, crop_size=(32, 32)):
        """
        合并多个 nc 文件中的 u/v 分量 → npy 文件，并裁剪为 32×32

        Parameters
        ----------
        file_list : list[str]
            nc 文件路径列表（例如2022、2023、2024）
        output_path : str
            输出 npy 文件路径
        crop_size : tuple
            裁剪后的 (lat, lon) 大小，默认(32, 32)
        """
        u_list, v_list = [], []

        for file in file_list:
            print(f"📂 正在读取: {file}")
            ds = xr.open_dataset(file, engine="netcdf4")
            u_list.append(ds['u100'].values)
            v_list.append(ds['v100'].values)
            ds.close()

        # 拼接时间维度
        u_all = np.concatenate(u_list, axis=0)
        v_all = np.concatenate(v_list, axis=0)
        print(f"拼接后形状 u:{u_all.shape}, v:{v_all.shape}")

        # 合并通道
        data = np.stack([u_all, v_all], axis=1)
        print(f"合并后形状 (seq,2,lat,lon): {data.shape}")

        # 自动裁剪为指定大小（默认删除最后几行几列）
        data_cropped = data[:, :, :crop_size[0], :crop_size[1]]
        print(f"裁剪后形状: {data_cropped.shape}")

        np.save(output_path, data_cropped)
        print(f"✅ 已保存至: {output_path}")

    # =====================================================
    @staticmethod
    def verify_point(file_path, npy_path, lat_val, lon_val, time_steps=5):
        """
        验证 nc 文件与 npy 文件在指定经纬度点上的一致性

        Parameters
        ----------
        file_path : str
            原始 nc 文件路径
        npy_path : str
            转换后的 npy 文件路径
        lat_val, lon_val : float
            目标经纬度值
        time_steps : int
            比较的时间步数
        """
        ds = xr.open_dataset(file_path, engine="netcdf4")
        lat = ds['latitude'].values
        lon = ds['longitude'].values

        # 找索引
        lat_idx = np.where(lat == lat_val)[0][0]
        lon_idx = np.where(lon == lon_val)[0][0]

        print(f"纬度 {lat_val} 索引 {lat_idx}/{len(lat)}, 经度 {lon_val} 索引 {lon_idx}/{len(lon)}")

        # 提取nc中前time_steps数据
        u_nc = ds['u100'].values[:time_steps, lat_idx, lon_idx]
        v_nc = ds['v100'].values[:time_steps, lat_idx, lon_idx]
        ds.close()

        # 加载npy文件
        npy_data = np.load(npy_path)
        u_npy = npy_data[:time_steps, 0, lat_idx, lon_idx]
        v_npy = npy_data[:time_steps, 1, lat_idx, lon_idx]

        print("\n🔍 对比前5个时间步:")
        print("u100 (nc):", u_nc)
        print("u100 (npy):", u_npy)
        print("v100 (nc):", v_nc)
        print("v100 (npy):", v_npy)

        print("\n✅ 匹配结果:")
        print("u 匹配:", np.allclose(u_nc, u_npy))
        print("v 匹配:", np.allclose(v_nc, v_npy))



    @staticmethod
    def inspect_npy(npy_path, sample_fraction=0.05):
        """
        查看 .npy 文件的基本结构、维度信息、数据范围与样例内容

        参数:
        ----------
        npy_path : str
            npy 文件路径
        sample_fraction : float, 可选
            显示样本比例 (默认 0.1，即显示 10% 数据用于预览)
        """

        print(f"🔍 正在检查 npy 文件: {npy_path}")
        data = np.load(npy_path)

        print("\n📦 基本信息:")
        print(f"类型: {type(data)}")
        print(f"数据类型: {data.dtype}")
        print(f"形状: {data.shape}")

        # 判断维度含义
        # 因为.npy文件只保存了原始的NumPy数组数据（即纯数值），但没有任何语义信息。
        # 不像.nc文件那样保存了维度名（latitude、longitude、time等） 和变量名（u100、v100等）
        ndim = data.ndim
        dim_info = {
            2: "可能是 (time, feature)",
            3: "可能是 (time, lat, lon)",
            4: "可能是 (time, var, lat, lon)",
        }
        print(f"维度说明: {dim_info.get(ndim, '未知结构，请人工确认')}")

        print("\n📈 数值统计:")
        print(f"最小值: {np.nanmin(data)}")
        print(f"最大值: {np.nanmax(data)}")
        print(f"均值: {np.nanmean(data):.4f}")
        print(f"标准差: {np.nanstd(data):.4f}")
        print(f"是否含有 NaN: {np.isnan(data).any()}")

        # 取部分样本
        total_size = data.shape[0]
        sample_size = max(1, int(total_size * sample_fraction))
        sample_data = data[:sample_size]

        print(f"\n📊 数据样例 (前 {sample_size}/{total_size} 个时间步):")
        print(sample_data)

        print("\n✅ 检查完成。")

    def inspect_npz(npz_path):
        """
        查看 npz 文件的内部结构与内容摘要
        """
        data = np.load(npz_path)
        print(f"✅ 成功加载文件: {npz_path}")
        print(f"包含的键名 (keys): {data.files}\n")

        # 遍历所有 key
        for key in data.files:
            arr = data[key]
            print(f"🔸 [{key}]")
            print(f"   形状 shape: {arr.shape}")
            print(f"   数据类型 dtype: {arr.dtype}")

            # 打印前几个值（避免太大）
            flat = arr.flatten()
            sample = flat[:5] if flat.size > 5 else flat
            print(f"   前几个值: {sample}\n")

        print("🎯 完成查看。")
