import { useEffect } from 'react'
import { Card, Col, Row, Statistic, Table, Typography } from 'antd'
import Plot from 'react-plotly.js'
import { api } from '../api'
import { useAnalysisStore } from '../store'

export default function Dashboard() {
  const { overview, clusters, setOverview, setClusters } = useAnalysisStore()

  useEffect(() => {
    api.get('/batch/overview').then((res) => setOverview(res.data)).catch(() => undefined)
    api.get('/batch/clusters').then((res) => setClusters(res.data)).catch(() => undefined)
  }, [setOverview, setClusters])

  const stageDistribution = overview?.segmentation?.stage_distribution || {}
  const clusterProfiles = clusters?.profiles || []

  return (
    <div>
      <Typography.Title level={3}>Dashboard</Typography.Title>
      <Row gutter={16}>
        <Col span={8}><Card><Statistic title="总会话数" value={overview?.meta?.total_sessions || 0} /></Card></Col>
        <Col span={8}><Card><Statistic title="平均事件数" value={overview?.preprocessing?.avg_events_per_session || 0} /></Card></Col>
        <Col span={8}><Card><Statistic title="痛点类型数" value={overview?.pain_points_summary?.length || 0} /></Card></Col>
      </Row>
      <Row gutter={16} style={{ marginTop: 16 }}>
        <Col span={12}>
          <Card title="阶段分布">
            <Plot
              data={[{ type: 'bar', x: Object.keys(stageDistribution), y: Object.values(stageDistribution) as number[] }]}
              layout={{ width: 500, height: 320, margin: { l: 40, r: 20, t: 20, b: 40 } }}
            />
          </Card>
        </Col>
        <Col span={12}>
          <Card title="聚类概况">
            <Table
              rowKey="id"
              pagination={false}
              columns={[
                { title: '类别', dataIndex: 'id' },
                { title: '规模', dataIndex: 'size' },
                { title: '描述', dataIndex: 'description' },
              ]}
              dataSource={clusterProfiles}
            />
          </Card>
        </Col>
      </Row>
    </div>
  )
}
