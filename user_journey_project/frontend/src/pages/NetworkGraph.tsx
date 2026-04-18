import { useEffect } from 'react'
import { Card, Table, Typography } from 'antd'
import { api } from '../api'
import { useAnalysisStore } from '../store'

export default function NetworkGraph() {
  const { network, setNetwork } = useAnalysisStore()
  useEffect(() => {
    api.get('/batch/network').then((res) => setNetwork(res.data)).catch(() => undefined)
  }, [setNetwork])

  return (
    <div>
      <Typography.Title level={3}>Network</Typography.Title>
      <Card title="节点列表">
        <Table
          rowKey="id"
          dataSource={network?.nodes || []}
          columns={[
            { title: 'Node', dataIndex: 'id' },
            { title: 'PageRank', dataIndex: 'pagerank' },
            { title: 'Betweenness', dataIndex: 'betweenness' },
            { title: '瓶颈', dataIndex: 'is_bottleneck', render: (v: boolean) => (v ? '是' : '否') },
          ]}
        />
      </Card>
    </div>
  )
}
