from backend.api.model.data_sources import DataSource


class DataSourceService:

    @staticmethod
    def get(**filters):
        """根据条件查询数据源"""
        query = DataSource.query.filter_by(**filters)
        return query.all()

    @staticmethod
    def paginate(page=1, size=10, **filters):
        query = DataSource.query.filter_by(**filters)
        total = query.count()
        items = query.limit(size).offset((page-1)*size).all()
        return {
            "total": total,
            "page": page,
            "size": size,
            "items": DataSource.to_list(items)
        }
