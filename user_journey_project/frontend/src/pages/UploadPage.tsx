import { useState } from 'react'
import { Button, Card, Progress, Space, Typography, Upload, message } from 'antd'
import { useNavigate } from 'react-router-dom'
import { UploadOutlined } from '@ant-design/icons'
import { api } from '../api'

export default function UploadPage() {
  const [jobId, setJobId] = useState<string | null>(null)
  const [progress, setProgress] = useState(0)
  const navigate = useNavigate()

  const pollStatus = async (id: string) => {
    const timer = setInterval(async () => {
      const res = await api.get(`/status/${id}`)
      setProgress(Math.round((res.data.progress || 0) * 100))
      if (res.data.status === 'done') {
        clearInterval(timer)
        message.success('分析完成')
        navigate('/dashboard')
      }
      if (res.data.status === 'failed') {
        clearInterval(timer)
        message.error(res.data.error || '分析失败')
      }
    }, 1500)
  }

  return (
    <Card>
      <Space direction="vertical" size="large" style={{ width: '100%' }}>
        <Typography.Title level={3}>上传用户旅程 CSV</Typography.Title>
        <Upload
          accept=".csv"
          showUploadList={false}
          customRequest={async ({ file, onSuccess, onError }) => {
            try {
              const formData = new FormData()
              formData.append('file', file as Blob)
              const res = await api.post('/upload', formData)
              setJobId(res.data.job_id)
              pollStatus(res.data.job_id)
              onSuccess?.(res.data)
            } catch (err) {
              onError?.(err as Error)
            }
          }}
        >
          <Button icon={<UploadOutlined />}>选择并上传 CSV</Button>
        </Upload>
        {jobId && (
          <div>
            <Typography.Text>任务 ID: {jobId}</Typography.Text>
            <Progress percent={progress} />
          </div>
        )}
      </Space>
    </Card>
  )
}
